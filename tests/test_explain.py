"""Fast synthetic unit tests for leak-safe model interpretation (src/explain.py)."""

from __future__ import annotations

import builtins
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from src.explain import (
    compute_original_shap,
    compute_pd_decile_summary,
    compute_permutation_importance_table,
    get_transformed_feature_origin_map,
    plot_pd_decile_profile,
    plot_permutation_comparison,
    plot_shap_beeswarm,
    plot_shap_dependence,
    plot_shap_waterfall,
    stratified_sample_indices,
)
from src.modeling import build_pipeline


def _synthetic_explain_data(n: int = 400, seed: int = 123) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    signal_num = rng.normal(loc=50.0, scale=10.0, size=n)
    skew_with_nan = np.where(rng.uniform(size=n) < 0.25, np.nan, rng.lognormal(mean=2.0, sigma=0.8, size=n))
    mths_since_delinq = np.where(rng.uniform(size=n) < 0.5, np.nan, rng.integers(0, 60, size=n).astype(float))
    noise_num = rng.normal(loc=0.0, scale=1.0, size=n)
    term_m = rng.choice([36.0, 60.0], size=n)
    home_ownership_cat = rng.choice(["rent_apt", "own_house", "mort_gage_1"], size=n)
    loan_purpose_type = rng.choice(["debt_consol", "credit_card_x"], size=n)

    logit = (
        -0.5
        + 0.14 * (signal_num - 50.0)
        + np.where(home_ownership_cat == "rent_apt", 0.7, -0.4)
        + np.where(term_m == 60.0, 0.4, -0.2)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    y = (rng.uniform(size=n) < prob).astype("int64")

    X = pd.DataFrame(
        {
            "signal_num": signal_num,
            "skew_with_nan": skew_with_nan,
            "mths_since_delinq": mths_since_delinq,
            "noise_num": noise_num,
            "term_m": term_m,
            "home_ownership_cat": pd.Series(home_ownership_cat, dtype="object"),
            "loan_purpose_type": pd.Series(loan_purpose_type, dtype="object"),
        }
    )
    return X, y


def test_stratified_sample_indices_preserves_proportions_and_handles_edge_cases() -> None:
    y = np.array([0] * 900 + [1] * 100)
    idx = stratified_sample_indices(y, 100, seed=42)
    assert len(idx) == 100
    assert len(np.unique(idx)) == 100
    assert y[idx].sum() == 10

    # Rare minority class still receives >= 1 sample when feasible
    y_rare = np.array([0] * 998 + [1] * 2)
    idx_rare = stratified_sample_indices(y_rare, 50, seed=42)
    assert len(idx_rare) == 50
    assert y_rare[idx_rare].sum() >= 1

    # n_samples >= len(y) returns full range
    full = stratified_sample_indices(y, 2000, seed=42)
    np.testing.assert_array_equal(full, np.arange(len(y)))

    # Single-class falls back cleanly
    y_single = np.zeros(200, dtype=int)
    idx_single = stratified_sample_indices(y_single, 40, seed=42)
    assert len(idx_single) == 40
    assert len(np.unique(idx_single)) == 40


@pytest.mark.parametrize(
    ("model_type", "params"),
    [
        ("logistic", {"C": 1.0, "l1_ratio": 0.0, "max_iter": 500}),
        ("random_forest", {"n_estimators": 20, "max_depth": 4}),
        ("xgboost", {"n_estimators": 20, "max_depth": 3, "learning_rate": 0.1}),
    ],
)
def test_get_transformed_feature_origin_map_handles_missing_indicators_and_underscores(
    model_type: str, params: dict
) -> None:
    X, y = _synthetic_explain_data()
    pipe = build_pipeline(model_type, params).fit(X, y)
    transformed, origins = get_transformed_feature_origin_map(pipe)

    Z = pipe[:-1].transform(X)
    assert len(transformed) == len(origins) == Z.shape[1]

    # Underscores in both column names and category values must map back to exact parent column
    for t_name, orig in zip(transformed, origins):
        if t_name.startswith("home_ownership_cat_"):
            assert orig == "home_ownership_cat"
        elif t_name.startswith("loan_purpose_type_"):
            assert orig == "loan_purpose_type"
        elif t_name.startswith("missingindicator_"):
            assert orig == t_name.removeprefix("missingindicator_")
        else:
            assert orig == t_name

    if model_type in ("logistic", "random_forest"):
        assert any(t.startswith("missingindicator_") for t in transformed)
        assert "skew_with_nan" in origins
        assert "mths_since_delinq" in origins

    # Empty categorical columns case
    X_num_only = X.select_dtypes(include="number").copy()
    pipe_num = build_pipeline(model_type, params).fit(X_num_only, y)
    tr_num, orig_num = get_transformed_feature_origin_map(pipe_num)
    assert len(tr_num) == len(orig_num) == pipe_num[:-1].transform(X_num_only).shape[1]


def test_logistic_exact_shap_additivity_and_scale_invariance() -> None:
    X, y = _synthetic_explain_data(n=500, seed=7)
    X_tr, y_tr = X.iloc[:300], y[:300]
    X_va, y_va = X.iloc[300:], y[300:]

    params = {"C": 1.0, "l1_ratio": 0.0, "max_iter": 1000}
    pipe = build_pipeline("logistic", params).fit(X_tr, y_tr)
    res = compute_original_shap(pipe, "logistic", X_tr, X_va, y_eval=y_va, n_eval=150, n_bg=200, seed=42)

    assert res.unit == "log_odds"
    Z_eval = pipe[:-1].transform(res.raw_features)
    margins = pipe.named_steps["clf"].decision_function(Z_eval)
    reconstructed = res.base_value + res.values.sum(axis=1).to_numpy()
    np.testing.assert_allclose(reconstructed, margins, atol=1e-9)

    # Scale invariance: multiplying symmetric numeric feature by 100.0 preserves aggregated SHAP
    X_tr_scaled = X_tr.copy()
    X_va_scaled = X_va.copy()
    X_tr_scaled["signal_num"] *= 100.0
    X_va_scaled["signal_num"] *= 100.0
    pipe_scaled = build_pipeline("logistic", params).fit(X_tr_scaled, y_tr)
    res_scaled = compute_original_shap(
        pipe_scaled, "logistic", X_tr_scaled, X_va_scaled, y_eval=y_va, n_eval=150, n_bg=200, seed=42
    )
    np.testing.assert_allclose(res_scaled.values.to_numpy(), res.values.to_numpy(), atol=1e-6)


def test_xgboost_exact_treeshap_additivity_and_onehot_aggregation() -> None:
    X, y = _synthetic_explain_data(n=500, seed=11)
    X_tr, y_tr = X.iloc[:300], y[:300]
    X_va, y_va = X.iloc[300:], y[300:]

    pipe = build_pipeline("xgboost", {"n_estimators": 25, "max_depth": 3, "learning_rate": 0.1}).fit(X_tr, y_tr)
    res = compute_original_shap(pipe, "xgboost", X_tr, X_va, y_eval=y_va, n_eval=120, n_bg=200, seed=42)

    assert res.unit == "log_odds"
    assert set(res.values.columns) == set(X.columns)
    assert "home_ownership_cat" in res.values.columns
    assert not any(c.startswith("home_ownership_cat_") for c in res.values.columns)

    Z_eval = pipe[:-1].transform(res.raw_features)
    margins = pipe.named_steps["clf"].get_booster().predict(xgb.DMatrix(Z_eval), output_margin=True)
    reconstructed = res.base_value + res.values.sum(axis=1).to_numpy()
    np.testing.assert_allclose(reconstructed, margins, atol=1e-5)

    assert res.summary["share_pct"].sum() == pytest.approx(100.0, abs=1e-6)


def test_random_forest_shap_missing_package_error(monkeypatch) -> None:
    X, y = _synthetic_explain_data(n=200, seed=3)
    pipe = build_pipeline("random_forest", {"n_estimators": 10, "max_depth": 3}).fit(X, y)

    real_import = builtins.__import__

    def _mock_import(name, *args, **kwargs):
        if name == "shap":
            raise ImportError("No module named 'shap'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _mock_import)
    monkeypatch.delitem(sys.modules, "shap", raising=False)
    with pytest.raises(ImportError, match="Optional package 'shap' is required"):
        compute_original_shap(pipe, "random_forest", X, X, y_eval=y, n_eval=50, n_bg=50)


def test_permutation_importance_ranks_signal_above_noise() -> None:
    X, y = _synthetic_explain_data(n=600, seed=21)
    X_tr, y_tr = X.iloc[:400], y[:400]
    X_va, y_va = X.iloc[400:], y[400:]

    pipe = build_pipeline("logistic", {"C": 1.0, "l1_ratio": 0.0, "max_iter": 500}).fit(X_tr, y_tr)
    perm = compute_permutation_importance_table(pipe, X_va, y_va, n_samples=200, n_repeats=5, seed=42)

    assert list(perm.columns) == ["feature", "importance_mean", "importance_std", "importance_share_pct"]
    assert perm["importance_share_pct"].sum() == pytest.approx(100.0, abs=1e-6)

    sig_imp = perm.loc[perm["feature"] == "signal_num", "importance_mean"].iloc[0]
    noise_imp = perm.loc[perm["feature"] == "noise_num", "importance_mean"].iloc[0]
    assert sig_imp > noise_imp


def test_compute_pd_decile_summary_and_plotting_smoke() -> None:
    X, y = _synthetic_explain_data(n=500, seed=99)
    X_tr, y_tr = X.iloc[:300], y[:300]
    X_va, y_va = X.iloc[300:], y[300:]

    lr_pipe = build_pipeline("logistic", {"C": 1.0, "l1_ratio": 0.0, "max_iter": 500}).fit(X_tr, y_tr)
    xgb_pipe = build_pipeline("xgboost", {"n_estimators": 20, "max_depth": 3, "learning_rate": 0.1}).fit(X_tr, y_tr)

    perm_lr = compute_permutation_importance_table(lr_pipe, X_va, y_va, n_samples=200, n_repeats=3, seed=42)
    perm_xgb = compute_permutation_importance_table(xgb_pipe, X_va, y_va, n_samples=200, n_repeats=3, seed=42)

    shap_xgb = compute_original_shap(xgb_pipe, "xgboost", X_tr, X_va, y_eval=y_va, n_eval=150, n_bg=150, seed=42)

    pd_pred = xgb_pipe.predict_proba(X_va)[:, 1]
    excess_ret = np.where(y_va == 1, -0.25, 0.05) + 0.01 * np.random.default_rng(0).normal(size=len(y_va))
    mirr = excess_ret + 0.02
    decile_df = compute_pd_decile_summary(pd_pred, y_va, excess_ret, mirr=mirr, n_bins=10)

    expected_cols = {
        "decile",
        "n_loans",
        "pd_min",
        "pd_max",
        "mean_pd",
        "default_rate",
        "mean_excess_return",
        "std_excess_return",
        "within_decile_sharpe",
        "mean_mirr",
    }
    assert expected_cols <= set(decile_df.columns)
    assert decile_df["n_loans"].sum() == len(y_va)

    ax1 = plot_permutation_comparison({"logistic": perm_lr, "xgboost": perm_xgb}, top_k=5)
    ax2 = plot_shap_beeswarm(shap_xgb, top_k=5, max_points=100)
    ax3 = plot_shap_dependence(shap_xgb, "signal_num", color_by="term_m", max_points=100)
    ax4 = plot_pd_decile_profile(decile_df, pd_cutoff=float(np.quantile(pd_pred, 0.6)), title="Test Deciles")
    ax5 = plot_shap_waterfall(shap_xgb, row_pos=0, top_k=5)

    for ax in (ax1, ax2, ax3, ax4, ax5):
        assert ax is not None
    plt.close("all")
