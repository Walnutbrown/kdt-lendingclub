"""Synthetic-data tests for the Stage-3 modeling pipeline (src/modeling.py)."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.data_audit import LC_PRICING_COLS
from src.modeling import (
    CANDIDATE_GRID,
    INCLUDE_LC_PRICING_FEATURES,
    ClipLogTransform,
    DropCorrelatedColumns,
    DropHighVIFColumns,
    RecencyDecayTransform,
    SubGradeRateClassifier,
    approve_by_train_quantile,
    best_by_logloss,
    build_model_frame,
    build_pipeline,
    evaluate_frozen_policy,
    fit_final_policy,
    fold_masks,
    get_pipeline_vif_dropped,
    grid_edge_params,
    holdout_fold_check,
    run_cv,
    save_final_policy,
    summarize_cv,
)
from src.preprocessing import ALL_EVAL_ONLY_COLS

FOLDS = [
    {"fold": "F1", "train_start": "2013-01", "train_end": "2013-06", "val_start": "2013-07", "val_end": "2013-08"},
    {"fold": "F2", "train_start": "2013-01", "train_end": "2013-08", "val_start": "2013-09", "val_end": "2013-10"},
]
LR_PARAMS = {"C": 1.0, "l1_ratio": 0.0, "max_iter": 300}


def _synthetic_dev(n_per_month: int = 60, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    months = pd.period_range("2013-01", "2013-10", freq="M")
    issue = pd.DatetimeIndex(np.repeat(months.to_timestamp(), n_per_month))
    n = len(issue)
    dti_base = rng.uniform(0, 40, n)
    p_def = np.clip(0.05 + 0.008 * dti_base, 0.02, 0.60)
    y = (rng.uniform(size=n) < p_def).astype("int64")
    rev_acc = rng.integers(1, 15, n).astype("float64")
    il_acc = rng.integers(0, 10, n).astype("float64")
    mort_acc = rng.integers(0, 5, n).astype("float64")
    df = pd.DataFrame(
        {
            "id": [str(i) for i in range(n)],
            "issue_d": issue,
            "issue_ym": pd.Series(issue).dt.to_period("M").astype(str).to_numpy(),
            "loan_amnt": rng.uniform(1000, 30000, n),
            "annual_inc": rng.uniform(2e4, 2e5, n),
            "dti": np.where(rng.uniform(size=n) < 0.15, np.nan, dti_base),
            "mths_since_last_delinq": np.where(rng.uniform(size=n) < 0.6, np.nan, rng.integers(0, 80, n).astype(float)),
            "num_rev_accts": rev_acc,
            "num_il_tl": il_acc,
            "mort_acc": mort_acc,
            "total_acc": rev_acc + il_acc + mort_acc,  # exact multi-term sum identity (high VIF)
            "home_ownership": pd.Categorical(rng.choice(["RENT", "OWN", "MORTGAGE"], n)),
            "verification_status": pd.Categorical(rng.choice(["Verified", "Not Verified"], n)),
            "purpose": pd.Categorical(rng.choice(["debt_consolidation", "credit_card"], n)),
            "emp_length": pd.Categorical(rng.choice(["< 1 year", "3 years", "10+ years", None], n)),
            "credit_history_months": rng.uniform(12, 240, n),
            "fico_avg": rng.uniform(660, 800, n),
            "fold_const_col": pd.Categorical(["ConstantVal"] * n),  # zero variance in fold -> dropped
            "fold_sparse_col": np.nan,  # all missing in fold -> dropped
            "application_type": pd.Categorical(["Individual"] * n),  # Stage-2 unintroduced/const -> excluded in build_model_frame
            "sec_app_fico_range_low": np.nan,  # Stage-2 unintroduced -> excluded in build_model_frame
            "term_m": pd.array(rng.choice([36, 60], n), dtype="Int64"),
            # LC endogenous pricing / rating (held out of X by default; kept in df for MIRR & benchmark)
            "grade": pd.Categorical(rng.choice(list("ABCD"), n)),
            "sub_grade": pd.Categorical(rng.choice(["A1", "B3", "C5", "D2"], n)),
            "int_rate": rng.uniform(6.0, 24.0, n),
            "installment": 350.0,
            # evaluation-only
            "target_default": y,
            "loan_status": np.where(y == 1, "Charged Off", "Fully Paid"),
            "funded_amnt": 10000.0,
            "total_pymnt": np.where(y == 1, 4000.0, 11500.0),
            "recoveries": np.where(y == 1, 500.0, 0.0),
            "collection_recovery_fee": 0.0,
            "last_pymnt_d": issue + pd.DateOffset(months=30),
            "rf_rate": 0.01,
            "split_plan_a": "Train",
        }
    )
    return df


def test_model_frame_blocks_eval_and_lc_pricing_by_default_and_supports_toggle() -> None:
    df = _synthetic_dev()
    X = build_model_frame(df)
    assert set(X.columns).isdisjoint(ALL_EVAL_ONLY_COLS)
    assert set(X.columns).isdisjoint(LC_PRICING_COLS)
    assert {"credit_history_months", "fico_avg"} <= set(X.columns)
    assert set(X["emp_length"].dropna().unique()) == {0.0, 3.0, 10.0}

    # Optional toggle restores sub_grade (as ordinal 1..35), int_rate, installment while still blocking grade
    X_pricing = build_model_frame(df, include_lc_pricing=True)
    assert {"sub_grade", "int_rate", "installment"} <= set(X_pricing.columns)
    assert "grade" not in X_pricing.columns
    assert X_pricing["sub_grade"].dtype == "float64"
    assert set(X_pricing["sub_grade"].unique()) <= {1.0, 8.0, 15.0, 17.0}

    with pytest.raises(ValueError, match="leakage"):
        build_model_frame(df.assign(out_prncp=0.0))


@pytest.mark.parametrize("model_type", ["logistic", "random_forest"])
def test_preprocessing_statistics_fit_on_train_only(model_type: str) -> None:
    df = _synthetic_dev()
    X = build_model_frame(df)
    tr, va = fold_masks(df["issue_ym"], FOLDS[0])
    X_mod = X.copy()
    X_mod.loc[va, "dti"] = 1e6  # extreme Validation values must not move Train statistics
    X_mod.loc[va, "fold_sparse_col"] = 700.0  # observed only in Validation -> still dropped by Train rule
    params = LR_PARAMS if model_type == "logistic" else {"n_estimators": 10, "max_depth": 3}
    pipe = build_pipeline(model_type, params).fit(X_mod[tr], df["target_default"][tr])
    drop = pipe.named_steps["drop_sparse"]
    assert {"fold_sparse_col", "fold_const_col"} <= set(drop.dropped_columns_)
    num = pipe.named_steps["pre"].named_transformers_["num"]
    imputer = num if model_type == "random_forest" else num.named_steps["impute"]
    dti_idx = list(imputer.feature_names_in_).index("dti")
    assert imputer.statistics_[dti_idx] == pytest.approx(X.loc[tr, "dti"].median())


def test_model_specific_branches_vif_in_logistic_only_and_recency_decay() -> None:
    df = _synthetic_dev()
    X = build_model_frame(df)
    y = df["target_default"]

    # 1) RecencyDecayTransform maps NaN -> 0.0 (safest) and 0 months -> 1.0 (highest hazard)
    rec = RecencyDecayTransform().fit(pd.DataFrame({"mths_since_last_delinq": [np.nan, 0.0, 9.0], "dti": [10.0, 20.0, 30.0]}))
    out = rec.transform(pd.DataFrame({"mths_since_last_delinq": [np.nan, 0.0, 9.0], "dti": [10.0, 20.0, 30.0]}))
    np.testing.assert_allclose(out["mths_since_last_delinq"].to_numpy(), [0.0, 1.0, 0.1])

    # 2) Logistic prunes the total_acc = rev + il + mort linear identity via VIF<=10, while RF & XGB keep all
    lr_pipe = build_pipeline("logistic", LR_PARAMS).fit(X, y)
    vif_dropped = [col for col, _ in get_pipeline_vif_dropped(lr_pipe)]
    assert len(vif_dropped) >= 1
    assert set(vif_dropped) & {"total_acc", "num_rev_accts", "num_il_tl", "mort_acc"}

    rf_pipe = build_pipeline("random_forest", {"n_estimators": 10, "max_depth": 3}).fit(X, y)
    assert get_pipeline_vif_dropped(rf_pipe) == []
    assert "recency" in rf_pipe.named_steps

    xgb_pipe = build_pipeline("xgboost", {"n_estimators": 10, "max_depth": 3}).fit(X, y)
    assert get_pipeline_vif_dropped(xgb_pipe) == []
    assert "recency" not in xgb_pipe.named_steps


def test_clip_log_transform_preserves_zero_inflated_rare_delinquency_signals() -> None:
    rng = np.random.default_rng(0)
    skewed = rng.lognormal(10, 1, 1000)
    symmetric = rng.normal(0, 1, 1000)
    binary = rng.integers(0, 2, 1000).astype(float)
    # 99.5% zeros + 5 positive rare events -> 99th percentile is 0.0, must NOT collapse to all-zero!
    rare_delinq = np.zeros(1000, dtype=float)
    rare_delinq[:5] = [1.0, 2.0, 3.0, 10.0, 50.0]

    t = ClipLogTransform().fit(np.column_stack([skewed, symmetric, binary, rare_delinq]))
    assert t.lo_[3] == 0.0
    assert t.hi_[3] > 0.0  # positive-tail fallback prevented hi == 0 erasure!
    assert t.log_mask_.tolist() == [True, False, False, True]

    out = t.transform(np.array([[1e12, 100.0, 1.0, 100.0], [0.0, -100.0, 0.0, 0.0], [10.0, 0.0, 1.0, 2.0]]))
    assert out[0, 0] == pytest.approx(np.log1p(np.quantile(skewed, 0.99)))
    assert out[1, 0] == 0.0  # non-negative lower bound stays at 0.0 -> log1p(0) == 0.0
    assert out[0, 1] == pytest.approx(np.quantile(symmetric, 0.99))
    assert out[:, 2].tolist() == [1.0, 0.0, 1.0]
    assert out[1, 3] == 0.0 and out[2, 3] > 0.0 and out[0, 3] > out[2, 3]


def test_drop_high_vif_handles_exact_duplicates_and_multi_term_sum() -> None:
    rng = np.random.default_rng(7)
    a = rng.normal(size=400)
    b = rng.normal(size=400)
    c = rng.normal(size=400)
    X = pd.DataFrame(
        {
            "a": a,
            "b": b,
            "c": c,
            "sum_abc": a + b + c + 1e-3 * rng.normal(size=400),  # pairwise |r| ~ 0.58, but VIF >> 10
            "a_exact_dup": a.copy(),
        }
    )
    step = DropHighVIFColumns(max_vif=10.0).fit(X)
    assert "a_exact_dup" in step.dropped_columns_
    assert len(set(step.dropped_columns_) & {"a", "b", "c", "sum_abc"}) == 1
    out = step.transform(X)
    assert out.shape[1] == 3


def test_run_cv_oof_one_per_loan_and_matches_train_only_fit() -> None:
    df = _synthetic_dev()
    res = run_cv(df, "logistic", LR_PARAMS, folds=FOLDS)
    val_any = np.zeros(len(df), dtype=bool)
    for f in FOLDS:
        val_any |= fold_masks(df["issue_ym"], f)[1]
    assert not res.oof.index.duplicated().any()
    assert set(res.oof.index) == set(df.index[val_any])
    assert len(res.fold_metrics) == 2 and res.fold_metrics["auc"].between(0, 1).all()

    X = build_model_frame(df)
    tr, va = fold_masks(df["issue_ym"], FOLDS[1])
    manual = build_pipeline("logistic", LR_PARAMS).fit(X[tr], df["target_default"][tr])
    got = res.oof.loc[res.oof["fold"] == "F2", "pd"].to_numpy()
    np.testing.assert_allclose(got, manual.predict_proba(X[va])[:, 1])
    np.testing.assert_allclose(res.train_pd_by_fold["F2"], manual.predict_proba(X[tr])[:, 1])

    excess = pd.Series(np.where(df["target_default"] == 1, -0.2, 0.05), index=df.index)
    sel, hold = holdout_fold_check(res, excess, "F2")
    assert list(sel.fold_cutoffs) == ["F1"]
    assert hold.n_total == int(va.sum())
    assert (res.fold_metrics["n_iter"] > 0).all()
    assert bool(summarize_cv([res])["converged"].iloc[0])

    best = best_by_logloss([res, run_cv(df, "logistic", {**LR_PARAMS, "C": 0.01}, folds=FOLDS)])
    assert set(best) == {"logistic"}


def test_cutoff_is_q_quantile_of_development_pd(tmp_path) -> None:
    df = _synthetic_dev()
    policy = fit_final_policy(df, "logistic", LR_PARAMS, q=0.4)
    dev_pd = policy.pipeline.predict_proba(build_model_frame(df))[:, 1]
    assert policy.pd_cutoff == pytest.approx(np.quantile(dev_pd, 0.4))
    assert np.mean(dev_pd <= policy.pd_cutoff) == pytest.approx(0.4, abs=1 / len(df))
    cutoff, mask = approve_by_train_quantile(np.array([0.1, 0.5, 0.9]), np.array([0.0, 0.5, 1.0]), 0.5)
    assert cutoff == 0.5 and mask.tolist() == [True, True, False]

    model_path, meta_path = save_final_policy(policy, tmp_path)
    assert model_path.is_file() and meta_path.is_file()

    frozen = evaluate_frozen_policy(policy.pipeline, policy.pd_cutoff, _synthetic_dev(seed=1), n_bootstrap=20)
    assert 0.0 < frozen.metrics.approval_rate < 1.0
    assert frozen.block_ci.n_clusters == 10
    assert frozen.loans["approved"].mean() == pytest.approx(frozen.metrics.approval_rate)
    assert (frozen.loans["approved"] == (frozen.loans["pd"] <= policy.pd_cutoff)).all()


def test_subgrade_benchmark_works_when_subgrade_excluded_from_model_frame() -> None:
    X_tr = pd.DataFrame({"sub_grade": ["A1", "A1", "B2", "B2", "B2"]})
    clf = SubGradeRateClassifier().fit(X_tr, [0, 1, 1, 1, 0])
    p = clf.predict_proba(pd.DataFrame({"sub_grade": ["A1", "B2", "G5"]}))[:, 1]
    np.testing.assert_allclose(p, [0.5, 2 / 3, 0.6])

    df = _synthetic_dev()
    assert "sub_grade" not in build_model_frame(df).columns  # excluded from candidate models
    df["sub_grade"] = pd.Categorical(np.where(df["issue_ym"] <= "2013-06", "A1", "C3"))
    res = run_cv(df, "lc_subgrade", {}, folds=FOLDS)
    tr, _ = fold_masks(df["issue_ym"], FOLDS[0])
    f1 = res.oof.loc[res.oof["fold"] == "F1", "pd"]
    np.testing.assert_allclose(f1, df.loc[tr, "target_default"].mean())

    lc_pol = fit_final_policy(df, "lc_subgrade", {}, q=0.5)
    frozen_lc = evaluate_frozen_policy(lc_pol.pipeline, lc_pol.pd_cutoff, _synthetic_dev(seed=2), n_bootstrap=10)
    assert 0.0 <= frozen_lc.metrics.approval_rate <= 1.0


def test_grid_edge_params_flags_boundary_values() -> None:
    grid = [{"a": a, "b": b, "fixed": 1} for a in [1, 2, 3] for b in [None, 8, 16]]
    assert grid_edge_params("x", {"a": 2, "b": 16, "fixed": 1}, grid) == []
    assert grid_edge_params("x", {"a": 3, "b": 16, "fixed": 1}, grid) == ["a"]
    assert grid_edge_params("x", {"a": 1, "b": None, "fixed": 1}, grid) == ["a", "b"]
    assert grid_edge_params("x", {"a": 2, "b": 8, "fixed": 1}, grid) == ["b"]


def test_candidate_grid_has_interior_bracket_axes() -> None:
    assert len(CANDIDATE_GRID["logistic"]) == 4
    assert len(CANDIDATE_GRID["xgboost"]) == 16
    assert len(CANDIDATE_GRID["random_forest"]) == 9
    assert grid_edge_params("logistic", {"max_iter": 2000, "C": 0.01, "l1_ratio": 0.0}) == []
    assert (
        grid_edge_params(
            "xgboost",
            {
                "learning_rate": 0.05,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "min_child_weight": 10,
                "max_depth": 5,
                "n_estimators": 600,
            },
        )
        == []
    )
    assert (
        grid_edge_params(
            "random_forest",
            {
                "n_estimators": 300,
                "max_features": "sqrt",
                "max_samples": 0.5,
                "max_depth": 24,
                "min_samples_leaf": 25,
            },
        )
        == []
    )


def test_drop_correlated_uses_fit_data_and_keeps_first_of_pair() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(size=500)
    X_fit = pd.DataFrame(
        {"a": a, "a_dup": a * 2 + 1e-4 * rng.normal(size=500), "b": rng.normal(size=500), "cat": rng.choice(["x", "y"], 500)}
    )
    step = DropCorrelatedColumns().fit(X_fit)
    assert step.dropped_columns_ == ["a_dup"]
    assert list(step.transform(X_fit).columns) == ["a", "b", "cat"]
    X_new = X_fit.assign(a_dup=rng.normal(size=500))
    assert list(step.transform(X_new).columns) == ["a", "b", "cat"]


def test_lc_pricing_augmented_end_to_end_cv_refit_save_and_evaluate(tmp_path) -> None:
    assert INCLUDE_LC_PRICING_FEATURES is False

    rng = np.random.default_rng(11)
    df = _synthetic_dev(seed=11)
    df["installment"] = rng.uniform(120.0, 900.0, len(df))
    eval_df = _synthetic_dev(seed=22)
    eval_df["installment"] = rng.uniform(120.0, 900.0, len(eval_df))

    X_pricing = build_model_frame(df, include_lc_pricing=True)
    assert {"sub_grade", "int_rate", "installment"} <= set(X_pricing.columns)
    assert "grade" not in X_pricing.columns

    for model_type, params in [
        ("logistic", LR_PARAMS),
        ("xgboost", {"n_estimators": 10, "max_depth": 3, "learning_rate": 0.1}),
    ]:
        cv_res = run_cv(df, model_type, params, folds=FOLDS, include_lc_pricing=True)
        assert not cv_res.oof.index.duplicated().any()
        assert cv_res.fold_metrics["auc"].between(0, 1).all()

        policy = fit_final_policy(df, model_type, params, q=0.5, include_lc_pricing=True)
        assert policy.include_lc_pricing_features is True
        kept_cols = set(policy.pipeline.named_steps["drop_sparse"].keep_columns_)
        assert {"sub_grade", "int_rate", "installment"} <= kept_cols
        assert "grade" not in kept_cols

        out_dir = tmp_path / "lc_pricing" / model_type
        model_path, meta_path = save_final_policy(policy, out_dir)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        saved_bundle = joblib.load(model_path)
        assert meta["include_lc_pricing_features"] is True
        assert saved_bundle["include_lc_pricing_features"] is True

        frozen = evaluate_frozen_policy(
            saved_bundle["pipeline"],
            saved_bundle["pd_cutoff"],
            eval_df,
            n_bootstrap=20,
            include_lc_pricing=True,
        )
        assert 0.0 <= frozen.metrics.approval_rate <= 1.0
        assert (frozen.loans["approved"] == (frozen.loans["pd"] <= policy.pd_cutoff)).all()

    assert INCLUDE_LC_PRICING_FEATURES is False

