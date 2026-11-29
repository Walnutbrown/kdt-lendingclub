"""Synthetic-data tests for the Stage-3 modeling pipeline (src/modeling.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.modeling import (
    SubGradeRateClassifier,
    approve_by_train_quantile,
    best_by_logloss,
    build_model_frame,
    build_pipeline,
    evaluate_frozen_policy,
    fit_final_policy,
    DropCorrelatedColumns,
    fold_masks,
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
LR_PARAMS = {"C": 1.0, "l1_ratio": 0.0, "max_iter": 200}


def _synthetic_dev(n_per_month: int = 60, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    months = pd.period_range("2013-01", "2013-10", freq="M")
    issue = pd.DatetimeIndex(np.repeat(months.to_timestamp(), n_per_month))
    n = len(issue)
    int_rate = rng.uniform(0.05, 0.25, n)
    y = (rng.uniform(size=n) < int_rate).astype("int64")
    df = pd.DataFrame({
        "id": [str(i) for i in range(n)],
        "issue_d": issue,
        "issue_ym": pd.Series(issue).dt.to_period("M").astype(str).to_numpy(),
        "loan_amnt": rng.uniform(1000, 30000, n),
        "int_rate": int_rate,
        "installment": rng.uniform(100, 900, n),
        "annual_inc": rng.uniform(2e4, 2e5, n),
        "dti": np.where(rng.uniform(size=n) < 0.2, np.nan, rng.uniform(0, 40, n)),
        "grade": pd.Categorical(rng.choice(list("ABCD"), n)),
        "sub_grade": pd.Categorical(rng.choice(["A1", "B3", "C5", "D2"], n)),
        "home_ownership": pd.Categorical(rng.choice(["RENT", "OWN", "MORTGAGE"], n)),
        "emp_length": pd.Categorical(rng.choice(["< 1 year", "3 years", "10+ years", None], n)),
        "earliest_cr_line": issue - pd.to_timedelta(rng.integers(400, 8000, n), unit="D"),
        "fico_range_low": rng.uniform(660, 800, n).round(),
        "zip_code": rng.choice(["100xx", "200xx"], n),
        "application_type": pd.Categorical(["Individual"] * n),  # zero variance -> dropped
        "sec_app_fico_range_low": np.nan,  # all missing -> dropped
        "term_m": pd.array(rng.choice([36, 60], n), dtype="Int64"),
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
    })
    df["fico_range_high"] = df["fico_range_low"] + 4
    df["installment"] = 350.0
    return df


def test_model_frame_blocks_eval_only_columns() -> None:
    df = _synthetic_dev()
    X = build_model_frame(df)
    assert set(X.columns).isdisjoint(ALL_EVAL_ONLY_COLS)
    for c in ("earliest_cr_line", "fico_range_low", "fico_range_high", "zip_code"):
        assert c not in X.columns
    assert {"credit_history_months", "fico_avg"} <= set(X.columns)
    assert set(X["emp_length"].dropna().unique()) == {0.0, 3.0, 10.0}
    with pytest.raises(ValueError, match="leakage"):
        build_model_frame(df.assign(out_prncp=0.0))


@pytest.mark.parametrize("model_type", ["logistic", "random_forest"])
def test_preprocessing_statistics_fit_on_train_only(model_type: str) -> None:
    df = _synthetic_dev()
    X = build_model_frame(df)
    tr, va = fold_masks(df["issue_ym"], FOLDS[0])
    X_mod = X.copy()
    X_mod.loc[va, "dti"] = 1e6  # extreme Validation values must not move Train statistics
    X_mod.loc[va, "sec_app_fico_range_low"] = 700.0  # observed only in Validation -> still dropped
    params = LR_PARAMS if model_type == "logistic" else {"n_estimators": 10, "max_depth": 3}
    pipe = build_pipeline(model_type, params).fit(X_mod[tr], df["target_default"][tr])
    drop = pipe.named_steps["drop_sparse"]
    assert {"sec_app_fico_range_low", "application_type"} <= set(drop.dropped_columns_)
    num = pipe.named_steps["pre"].named_transformers_["num"]
    imputer = num if model_type == "random_forest" else num[0]
    dti_idx = list(imputer.feature_names_in_).index("dti")
    assert imputer.statistics_[dti_idx] == pytest.approx(X.loc[tr, "dti"].median())


def test_run_cv_oof_one_per_loan_and_matches_train_only_fit() -> None:
    df = _synthetic_dev()
    res = run_cv(df, "logistic", LR_PARAMS, folds=FOLDS)
    val_any = np.zeros(len(df), dtype=bool)
    for f in FOLDS:
        val_any |= fold_masks(df["issue_ym"], f)[1]
    assert not res.oof.index.duplicated().any()
    assert set(res.oof.index) == set(df.index[val_any])
    assert len(res.fold_metrics) == 2 and res.fold_metrics["auc"].between(0, 1).all()

    # Fold F2 Validation PD equals a model fit on F2 Train rows alone (Validation unseen).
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


def test_subgrade_benchmark_uses_train_rates_and_unseen_fallback() -> None:
    X_tr = pd.DataFrame({"sub_grade": ["A1", "A1", "B2", "B2", "B2"]})
    clf = SubGradeRateClassifier().fit(X_tr, [0, 1, 1, 1, 0])
    p = clf.predict_proba(pd.DataFrame({"sub_grade": ["A1", "B2", "G5"]}))[:, 1]
    np.testing.assert_allclose(p, [0.5, 2 / 3, 0.6])  # G5 unseen -> overall Train rate 3/5

    df = _synthetic_dev()
    df["sub_grade"] = pd.Categorical(np.where(df["issue_ym"] <= "2013-06", "A1", "C3"))
    res = run_cv(df, "lc_subgrade", {}, folds=FOLDS)
    tr, _ = fold_masks(df["issue_ym"], FOLDS[0])
    f1 = res.oof.loc[res.oof["fold"] == "F1", "pd"]  # C3 never seen in F1 Train
    np.testing.assert_allclose(f1, df.loc[tr, "target_default"].mean())


def test_clip_log_transform_uses_fit_data_only() -> None:
    from src.modeling import ClipLogTransform

    rng = np.random.default_rng(0)
    skewed = rng.lognormal(10, 1, 1000)          # right-skewed, non-negative -> clip + log1p
    symmetric = rng.normal(0, 1, 1000)           # not skewed -> clip only
    binary = rng.integers(0, 2, 1000).astype(float)  # indicator -> untouched
    t = ClipLogTransform().fit(np.column_stack([skewed, symmetric, binary]))
    assert t.log_mask_.tolist() == [True, False, False]

    out = t.transform(np.array([[1e12, 100.0, 1.0], [0.0, -100.0, 0.0]]))
    assert out[0, 0] == pytest.approx(np.log1p(np.quantile(skewed, 0.99)))  # clipped at fit-data 99%
    assert out[1, 0] == pytest.approx(np.log1p(np.quantile(skewed, 0.01)))
    assert out[0, 1] == pytest.approx(np.quantile(symmetric, 0.99))
    assert out[:, 2].tolist() == [1.0, 0.0]


def test_grid_edge_params_flags_boundary_values() -> None:
    grid = [{"a": a, "b": b, "fixed": 1} for a in [1, 2, 3] for b in [None, 8, 16]]
    assert grid_edge_params("x", {"a": 2, "b": 16, "fixed": 1}, grid) == []
    assert grid_edge_params("x", {"a": 3, "b": 16, "fixed": 1}, grid) == ["a"]
    assert grid_edge_params("x", {"a": 1, "b": None, "fixed": 1}, grid) == ["a", "b"]  # None = largest
    assert grid_edge_params("x", {"a": 2, "b": 8, "fixed": 1}, grid) == ["b"]


def test_drop_correlated_uses_fit_data_and_keeps_first_of_pair() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(size=500)
    X_fit = pd.DataFrame({"a": a, "a_dup": a * 2 + 1e-4 * rng.normal(size=500), "b": rng.normal(size=500),
                          "cat": rng.choice(["x", "y"], 500)})
    step = DropCorrelatedColumns().fit(X_fit)
    assert step.dropped_columns_ == ["a_dup"]
    assert list(step.transform(X_fit).columns) == ["a", "b", "cat"]
    # Decorrelated data at transform time does not change what was learned at fit time.
    X_new = X_fit.assign(a_dup=rng.normal(size=500))
    assert list(step.transform(X_new).columns) == ["a", "b", "cat"]


def test_sub_grade_is_ordinal_and_grade_dropped() -> None:
    X = build_model_frame(_synthetic_dev())
    assert "grade" not in X.columns
    assert X["sub_grade"].dtype == "float64"
    assert set(X["sub_grade"].unique()) <= {1.0, 8.0, 15.0, 17.0}  # A1, B3, C5, D2
