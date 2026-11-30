"""Leak-safe, transformation-invariant model interpretation and storytelling helpers."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from sklearn.compose import ColumnTransformer
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from src.modeling import SEED


def stratified_sample_indices(y: np.ndarray, n_samples: int, seed: int = SEED) -> np.ndarray:
    """Return sorted row indices preserving class proportions when feasible.

    When ``len(y) <= n_samples``, returns all indices ``0 .. len(y) - 1``.
    When both/multiple classes are present and ``n_samples >= n_classes``, allocates
    at least 1 sample per class (capped by class count) and distributes the remainder
    by largest-remainder rounding. Falls back to uniform subsampling if single-class
    or ``n_samples < n_classes``.
    """
    if n_samples <= 0:
        raise ValueError("n_samples must be positive.")
    y_arr = np.asarray(y)
    n_total = len(y_arr)
    if n_total <= n_samples:
        return np.arange(n_total, dtype=int)

    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y_arr, return_counts=True)
    if len(classes) < 2 or n_samples < len(classes):
        return np.sort(rng.choice(n_total, size=n_samples, replace=False)).astype(int)

    raw_quotas = n_samples * (counts / float(n_total))
    alloc = np.maximum(1, np.floor(raw_quotas).astype(int))
    alloc = np.minimum(alloc, counts)

    # Adjust allocations to sum exactly to n_samples while keeping 1 <= alloc <= counts
    diff = int(n_samples - alloc.sum())
    if diff > 0:
        remainders = raw_quotas - alloc
        order = np.argsort(-remainders)
        while diff > 0:
            progressed = False
            for idx in order:
                if alloc[idx] < counts[idx] and diff > 0:
                    alloc[idx] += 1
                    diff -= 1
                    progressed = True
            if not progressed:
                break
    elif diff < 0:
        excess = -diff
        order = np.argsort(raw_quotas - alloc)
        while excess > 0:
            progressed = False
            for idx in order:
                if alloc[idx] > 1 and excess > 0:
                    alloc[idx] -= 1
                    excess -= 1
                    progressed = True
            if not progressed:
                break

    chosen = []
    for cls_val, k in zip(classes, alloc):
        cls_indices = np.flatnonzero(y_arr == cls_val)
        chosen.append(rng.choice(cls_indices, size=int(k), replace=False))
    return np.sort(np.concatenate(chosen)).astype(int)


def _resolve_column_names(pre: ColumnTransformer, cols) -> list[str]:
    """Resolve ColumnTransformer column specification (names, integer indices, or bool mask) to strings."""
    if isinstance(cols, slice):
        names = [str(c) for c in pre.feature_names_in_]
        return names[cols]
    cols_arr = np.asarray(cols)
    if cols_arr.size == 0:
        return []
    if cols_arr.dtype == bool:
        return [str(c) for c in np.asarray(pre.feature_names_in_)[cols_arr]]
    if np.issubdtype(cols_arr.dtype, np.integer):
        names = [str(c) for c in pre.feature_names_in_]
        return [names[int(i)] for i in cols_arr]
    return [str(c) for c in cols_arr.tolist()]


def get_transformed_feature_origin_map(pipeline: Pipeline) -> tuple[list[str], list[str]]:
    """Map every transformed feature column from ``pipeline.named_steps['pre']`` to its original column name.

    Returns ``(transformed_names, original_names)`` in exact transformed column order:
    - Numeric branch: ``missingindicator_<col>`` maps to ``<col>``; all other numeric outputs map to themselves.
    - Categorical branch (``OneHotEncoder``): maps every dummy column via ``feature_names_in_``,
      ``categories_``, and ``drop_idx_`` back to its exact parent column (never splitting on ``'_'``).
    """
    pre = pipeline.named_steps.get("pre")
    if not isinstance(pre, ColumnTransformer):
        raise ValueError("pipeline.named_steps['pre'] must be a fitted ColumnTransformer.")

    transformed_names: list[str] = []
    original_names: list[str] = []

    for name, tr, cols in pre.transformers_:
        if tr == "drop":
            continue
        col_names = _resolve_column_names(pre, cols)
        if len(col_names) == 0:
            continue

        if name == "num":
            if tr == "passthrough":
                num_out = list(col_names)
            else:
                num_out = [str(x) for x in tr.get_feature_names_out(col_names)]
            transformed_names.extend(num_out)
            for feat in num_out:
                if feat.startswith("missingindicator_"):
                    original_names.append(feat[len("missingindicator_") :])
                else:
                    original_names.append(feat)
        elif name == "cat":
            cat_features = [str(c) for c in getattr(tr, "feature_names_in_", col_names)]
            cat_out = [str(x) for x in tr.get_feature_names_out(cat_features)]
            drop_idx = getattr(tr, "drop_idx_", None)

            cat_origins: list[str] = []
            for idx, parent_col in enumerate(cat_features):
                n_cats = len(tr.categories_[idx])
                if drop_idx is not None and drop_idx[idx] is not None:
                    n_cats -= 1
                cat_origins.extend([parent_col] * n_cats)

            if len(cat_origins) != len(cat_out):
                raise AssertionError(
                    f"OneHotEncoder origin length ({len(cat_origins)}) != output length ({len(cat_out)})."
                )
            transformed_names.extend(cat_out)
            original_names.extend(cat_origins)
        else:
            out = list(col_names) if tr == "passthrough" else [str(x) for x in tr.get_feature_names_out(col_names)]
            transformed_names.extend(out)
            original_names.extend(out)

    pre_out = [str(x) for x in pre.get_feature_names_out()]
    if len(transformed_names) != len(original_names) or len(transformed_names) != len(pre_out):
        raise AssertionError(
            f"Feature origin map length mismatch: transformed={len(transformed_names)}, "
            f"original={len(original_names)}, pre_out={len(pre_out)}."
        )
    return transformed_names, original_names


def compute_permutation_importance_table(
    pipeline: Pipeline,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    *,
    n_samples: int = 10_000,
    n_repeats: int = 5,
    seed: int = SEED,
) -> pd.DataFrame:
    """Compute log-loss permutation importance on original ``X_val`` columns (outside ``pipeline``)."""
    y_arr = np.asarray(y_val)
    idx = stratified_sample_indices(y_arr, n_samples, seed=seed)
    X_s = X_val.iloc[idx]
    y_s = y_arr[idx]

    res = permutation_importance(
        pipeline,
        X_s,
        y_s,
        scoring="neg_log_loss",
        n_repeats=n_repeats,
        random_state=seed,
        n_jobs=-1,
    )
    imp_mean = np.asarray(res.importances_mean, dtype="float64")
    imp_std = np.asarray(res.importances_std, dtype="float64")
    pos = np.maximum(imp_mean, 0.0)
    pos_sum = float(pos.sum())
    share_pct = (pos / pos_sum * 100.0) if pos_sum > 0.0 else np.zeros_like(pos)

    df = pd.DataFrame(
        {
            "feature": list(X_val.columns),
            "importance_mean": imp_mean,
            "importance_std": imp_std,
            "importance_share_pct": share_pct,
        }
    )
    return df.sort_values("importance_mean", ascending=False).reset_index(drop=True)


@dataclass
class OriginalShapResult:
    """Original-feature aggregated SHAP values and summary statistics."""

    model_type: str
    unit: str
    base_value: float
    values: pd.DataFrame
    summary: pd.DataFrame
    raw_features: pd.DataFrame


def _to_dense_float64(arr) -> np.ndarray:
    if hasattr(arr, "toarray"):
        arr = arr.toarray()
    return np.asarray(arr, dtype="float64")


def compute_original_shap(
    pipeline: Pipeline,
    model_type: str,
    X_bg: pd.DataFrame,
    X_eval: pd.DataFrame,
    *,
    y_eval: np.ndarray | None = None,
    n_eval: int = 5_000,
    n_bg: int = 2_000,
    seed: int = SEED,
) -> OriginalShapResult:
    """Compute exact transformed-space SHAP and aggregate back to original feature columns."""
    rng = np.random.default_rng(seed)
    if y_eval is not None:
        eval_idx = stratified_sample_indices(np.asarray(y_eval), n_eval, seed=seed)
    elif len(X_eval) > n_eval:
        eval_idx = np.sort(rng.choice(len(X_eval), size=n_eval, replace=False)).astype(int)
    else:
        eval_idx = np.arange(len(X_eval), dtype=int)
    X_eval_s = X_eval.iloc[eval_idx].copy()

    if len(X_bg) > n_bg:
        bg_idx = np.sort(rng.choice(len(X_bg), size=n_bg, replace=False)).astype(int)
        X_bg_s = X_bg.iloc[bg_idx]
    else:
        X_bg_s = X_bg

    pre_pipe = pipeline[:-1]
    Z_bg = _to_dense_float64(pre_pipe.transform(X_bg_s))
    Z_eval = _to_dense_float64(pre_pipe.transform(X_eval_s))
    _, original_names = get_transformed_feature_origin_map(pipeline)

    if Z_eval.shape[1] != len(original_names):
        raise AssertionError(
            f"Transformed width ({Z_eval.shape[1]}) != feature origin map length ({len(original_names)})."
        )

    clf = pipeline.named_steps.get("clf", pipeline[-1])

    if model_type == "logistic":
        unit = "log_odds"
        bg_mean = Z_bg.mean(axis=0)
        coef = clf.coef_.ravel().astype("float64")
        intercept = float(clf.intercept_.ravel()[0])
        phi_trans = (Z_eval - bg_mean) * coef
        base_value = float(intercept + np.dot(bg_mean, coef))
    elif model_type == "xgboost":
        import xgboost as xgb

        unit = "log_odds"
        contribs = clf.get_booster().predict(xgb.DMatrix(Z_eval), pred_contribs=True)
        phi_trans = contribs[:, :-1].astype("float64")
        base_value = float(contribs[0, -1])
    elif model_type == "random_forest":
        try:
            shap = importlib.import_module("shap")
        except ImportError as exc:
            raise ImportError(
                "Optional package 'shap' is required for random_forest TreeSHAP; "
                "use logistic/xgboost exact SHAP or compute_permutation_importance_table instead."
            ) from exc

        unit = "probability"
        explainer = shap.TreeExplainer(clf)
        sv = explainer.shap_values(Z_eval)
        if isinstance(sv, list):
            phi_trans = np.asarray(sv[1], dtype="float64")
        else:
            sv_arr = np.asarray(sv, dtype="float64")
            phi_trans = sv_arr[:, :, 1] if sv_arr.ndim == 3 else sv_arr
        ev = np.asarray(explainer.expected_value, dtype="float64").ravel()
        base_value = float(ev[1] if ev.size > 1 else ev[0])
    else:
        raise ValueError(f"Unsupported model_type for SHAP: {model_type!r}")

    unique_origins = list(dict.fromkeys(original_names))
    origin_groups: dict[str, list[int]] = {orig: [] for orig in unique_origins}
    for col_idx, orig in enumerate(original_names):
        origin_groups[orig].append(col_idx)

    agg = np.empty((len(X_eval_s), len(unique_origins)), dtype="float64")
    for out_idx, orig in enumerate(unique_origins):
        agg[:, out_idx] = phi_trans[:, origin_groups[orig]].sum(axis=1)

    values = pd.DataFrame(agg, index=X_eval_s.index, columns=unique_origins, dtype="float64")
    mean_abs = values.abs().mean(axis=0)
    total_abs = float(mean_abs.sum())
    share_pct = (mean_abs / total_abs * 100.0) if total_abs > 0.0 else mean_abs * 0.0
    summary = (
        pd.DataFrame(
            {
                "feature": unique_origins,
                "mean_abs_shap": mean_abs.to_numpy(dtype="float64"),
                "share_pct": share_pct.to_numpy(dtype="float64"),
                "mean_shap": values.mean(axis=0).to_numpy(dtype="float64"),
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    return OriginalShapResult(
        model_type=model_type,
        unit=unit,
        base_value=base_value,
        values=values,
        summary=summary,
        raw_features=X_eval_s,
    )


def compute_pd_decile_summary(
    pd_pred: np.ndarray,
    y_true: np.ndarray,
    excess_return: np.ndarray,
    *,
    mirr: np.ndarray | None = None,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Aggregate default rate, excess return, and within-decile Sharpe across PD quantile bins."""
    pd_arr = np.asarray(pd_pred, dtype="float64")
    y_arr = np.asarray(y_true, dtype="float64")
    ex_arr = np.asarray(excess_return, dtype="float64")
    mirr_arr = None if mirr is None else np.asarray(mirr, dtype="float64")

    if not (len(pd_arr) == len(y_arr) == len(ex_arr)):
        raise ValueError("pd_pred, y_true, and excess_return must have the same length.")
    if mirr_arr is not None and len(mirr_arr) != len(pd_arr):
        raise ValueError("mirr must have the same length as pd_pred.")

    bin_codes = pd.qcut(pd_arr, q=n_bins, labels=False, duplicates="drop")
    rows = []
    for b in np.sort(np.unique(bin_codes)):
        mask = bin_codes == b
        ex_sub = ex_arr[mask]
        mean_ex = float(np.mean(ex_sub))
        std_ex = float(np.std(ex_sub, ddof=1)) if len(ex_sub) > 1 else float("nan")
        sharpe = (mean_ex / std_ex) if (np.isfinite(std_ex) and std_ex > 0.0) else float("nan")
        row = {
            "decile": int(b) + 1,
            "n_loans": int(mask.sum()),
            "pd_min": float(np.min(pd_arr[mask])),
            "pd_max": float(np.max(pd_arr[mask])),
            "mean_pd": float(np.mean(pd_arr[mask])),
            "default_rate": float(np.mean(y_arr[mask])),
            "mean_excess_return": mean_ex,
            "std_excess_return": std_ex,
            "within_decile_sharpe": sharpe,
        }
        if mirr_arr is not None:
            row["mean_mirr"] = float(np.mean(mirr_arr[mask]))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("decile").reset_index(drop=True)


def _ensure_ax(ax, figsize: tuple[float, float]):
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    return ax


def plot_permutation_comparison(
    perm_by_model: dict[str, pd.DataFrame],
    *,
    top_k: int = 15,
    ax=None,
):
    """Plot grouped horizontal bar chart of ``importance_share_pct`` for top-K union features."""
    if not perm_by_model:
        raise ValueError("perm_by_model must not be empty.")
    ax = _ensure_ax(ax, figsize=(9.5, max(4.5, 0.38 * top_k + 1.5)))

    models = list(perm_by_model.keys())
    share_table = pd.DataFrame(
        {
            m: df.set_index("feature")["importance_share_pct"]
            for m, df in perm_by_model.items()
        }
    ).fillna(0.0)
    top_features = share_table.max(axis=1).sort_values(ascending=False).head(top_k).index
    plot_df = share_table.loc[top_features].iloc[::-1]  # largest at top

    y_pos = np.arange(len(plot_df), dtype="float64")
    n_models = len(models)
    height = min(0.8 / n_models, 0.28)
    offsets = (np.arange(n_models) - (n_models - 1) / 2.0) * height

    for m_idx, model_name in enumerate(models):
        ax.barh(
            y_pos + offsets[m_idx],
            plot_df[model_name].to_numpy(dtype="float64"),
            height=height,
            label=model_name,
            alpha=0.88,
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df.index.tolist(), fontsize=9)
    ax.set_xlabel("Permutation Importance Share (%)")
    ax.set_title(f"Top-{len(plot_df)} Permutation Importance Comparison")
    ax.grid(axis="x", linestyle=":", alpha=0.4)
    ax.legend()
    return ax


def plot_shap_beeswarm(
    shap_res: OriginalShapResult,
    *,
    top_k: int = 15,
    max_points: int = 2_000,
    seed: int = SEED,
    ax=None,
):
    """Plot jittered horizontal SHAP scatter for top-K original features colored by value quantile."""
    top_features = shap_res.summary["feature"].head(top_k).tolist()
    ax = _ensure_ax(ax, figsize=(8.5, max(4.5, 0.4 * len(top_features) + 1.5)))

    rng = np.random.default_rng(seed)
    n_rows = len(shap_res.values)
    if n_rows > max_points:
        idx = np.sort(rng.choice(n_rows, size=max_points, replace=False))
    else:
        idx = np.arange(n_rows, dtype=int)

    cmap = plt.get_cmap("coolwarm")
    has_numeric = False
    ordered_features = top_features[::-1]  # largest at top

    for y_idx, feat in enumerate(ordered_features):
        s_vals = shap_res.values[feat].iloc[idx].to_numpy(dtype="float64")
        jitter = rng.uniform(-0.28, 0.28, size=len(s_vals))
        y_coords = y_idx + jitter

        raw_col = shap_res.raw_features[feat].iloc[idx] if feat in shap_res.raw_features.columns else None
        if raw_col is not None and pd.api.types.is_numeric_dtype(raw_col):
            has_numeric = True
            num_arr = raw_col.to_numpy(dtype="float64")
            nan_mask = np.isnan(num_arr)
            if nan_mask.any():
                ax.scatter(
                    s_vals[nan_mask],
                    y_coords[nan_mask],
                    color="#999999",
                    s=10,
                    alpha=0.45,
                    edgecolors="none",
                )
            valid_mask = ~nan_mask
            if valid_mask.any():
                ranks = pd.Series(num_arr[valid_mask]).rank(pct=True).to_numpy(dtype="float64")
                ax.scatter(
                    s_vals[valid_mask],
                    y_coords[valid_mask],
                    c=ranks,
                    cmap=cmap,
                    vmin=0.0,
                    vmax=1.0,
                    s=10,
                    alpha=0.65,
                    edgecolors="none",
                )
        else:
            ax.scatter(
                s_vals,
                y_coords,
                color="#888888",
                s=10,
                alpha=0.5,
                edgecolors="none",
            )

    ax.axvline(0.0, color="black", linestyle="--", linewidth=0.9)
    ax.set_yticks(np.arange(len(ordered_features)))
    ax.set_yticklabels(ordered_features, fontsize=9)
    ax.set_xlabel(f"SHAP value ({shap_res.unit})")
    ax.set_title(f"{shap_res.model_type}: Top-{len(ordered_features)} SHAP Beeswarm")
    ax.grid(axis="x", linestyle=":", alpha=0.35)

    if has_numeric:
        sm = ScalarMappable(norm=Normalize(vmin=0.0, vmax=1.0), cmap=cmap)
        sm.set_array([])
        cbar = ax.figure.colorbar(sm, ax=ax, pad=0.02)
        cbar.set_ticks([0.0, 0.5, 1.0])
        cbar.set_ticklabels(["Low", "Mid", "High"])
        cbar.set_label("Feature quantile", fontsize=8)
    return ax


def plot_shap_dependence(
    shap_res: OriginalShapResult,
    feature: str,
    *,
    color_by: str | None = "term_m",
    max_points: int = 3_000,
    seed: int = SEED,
    ax=None,
):
    """Plot raw original feature value vs aggregated SHAP value, optionally colored by ``color_by``."""
    if feature not in shap_res.values.columns:
        raise KeyError(f"Feature {feature!r} not found in SHAP values.")
    if feature not in shap_res.raw_features.columns:
        raise KeyError(f"Feature {feature!r} not found in raw_features.")

    ax = _ensure_ax(ax, figsize=(6.5, 4.5))
    rng = np.random.default_rng(seed)
    n_rows = len(shap_res.values)
    idx = (
        np.sort(rng.choice(n_rows, size=max_points, replace=False))
        if n_rows > max_points
        else np.arange(n_rows, dtype=int)
    )

    x_raw = shap_res.raw_features[feature].iloc[idx]
    y_shap = shap_res.values[feature].iloc[idx].to_numpy(dtype="float64")

    is_num = pd.api.types.is_numeric_dtype(x_raw)
    if is_num:
        x_vals = x_raw.to_numpy(dtype="float64")
        valid_x = ~np.isnan(x_vals)
    else:
        cats = x_raw.astype("string").fillna("<NA>")
        uniq_cats = sorted(cats.unique().tolist())
        cat_map = {c: i for i, c in enumerate(uniq_cats)}
        x_vals = cats.map(cat_map).to_numpy(dtype="float64") + rng.uniform(-0.15, 0.15, size=len(cats))
        valid_x = np.ones(len(x_vals), dtype=bool)
        ax.set_xticks(range(len(uniq_cats)))
        ax.set_xticklabels(uniq_cats, rotation=25, ha="right", fontsize=8)

    has_color = color_by is not None and color_by in shap_res.raw_features.columns
    if has_color:
        c_raw = shap_res.raw_features[color_by].iloc[idx]
        uniq_c = c_raw.dropna().unique()
        if len(uniq_c) <= 6:
            for val in sorted(uniq_c, key=str):
                mask = valid_x & (c_raw == val).to_numpy()
                if not mask.any():
                    continue
                if color_by == "term_m" and isinstance(val, (int, float, np.integer, np.floating)):
                    label = f"{int(val)}m"
                else:
                    label = str(val)
                ax.scatter(x_vals[mask], y_shap[mask], s=12, alpha=0.55, label=label)
            na_mask = valid_x & c_raw.isna().to_numpy()
            if na_mask.any():
                ax.scatter(x_vals[na_mask], y_shap[na_mask], s=12, alpha=0.45, color="#999999", label="NaN")
            ax.legend(title=color_by, fontsize=8)
        else:
            c_num = pd.to_numeric(c_raw, errors="coerce").to_numpy(dtype="float64")
            ok = valid_x & (~np.isnan(c_num))
            sc = ax.scatter(x_vals[ok], y_shap[ok], c=c_num[ok], cmap="coolwarm", s=12, alpha=0.6)
            ax.figure.colorbar(sc, ax=ax, label=color_by)
    else:
        ax.scatter(x_vals[valid_x], y_shap[valid_x], s=12, alpha=0.55)

    ax.axhline(0.0, color="gray", linestyle=":", linewidth=0.9)
    ax.set_xlabel(feature)
    ax.set_ylabel(f"SHAP value ({shap_res.unit})")
    ax.set_title(f"{shap_res.model_type}: {feature}")
    ax.grid(True, linestyle=":", alpha=0.3)
    return ax


def _cutoff_x_position(decile_df: pd.DataFrame, pd_cutoff: float) -> float:
    """Compute x-axis coordinate of ``pd_cutoff`` relative to decile centers ``decile_df['decile']``."""
    x = decile_df["decile"].to_numpy(dtype="float64")
    pd_min = decile_df["pd_min"].to_numpy(dtype="float64")
    pd_max = decile_df["pd_max"].to_numpy(dtype="float64")

    if pd_cutoff <= pd_min[0]:
        return float(x[0] - 0.5)
    if pd_cutoff >= pd_max[-1]:
        return float(x[-1] + 0.5)

    for i in range(len(x)):
        if pd_cutoff <= pd_max[i]:
            span = pd_max[i] - pd_min[i]
            frac = 0.0 if span <= 0.0 else np.clip((pd_cutoff - pd_min[i]) / span, 0.0, 1.0)
            return float(x[i] - 0.5 + frac)
    return float(x[-1] + 0.5)


def plot_pd_decile_profile(
    decile_df: pd.DataFrame,
    *,
    pd_cutoff: float | None = None,
    title: str = "",
    ax=None,
):
    """Plot observed default rate bars with twin-axis mean excess return line across PD deciles."""
    ax = _ensure_ax(ax, figsize=(7.5, 4.5))
    x = decile_df["decile"].to_numpy(dtype="float64")
    def_rate_pct = decile_df["default_rate"].to_numpy(dtype="float64") * 100.0
    mean_ex_pct = decile_df["mean_excess_return"].to_numpy(dtype="float64") * 100.0

    bars = ax.bar(x, def_rate_pct, width=0.62, color="#4c72b0", alpha=0.72, label="Observed default rate (%)")
    ax.set_xticks(x)
    ax.set_xticklabels([str(int(d)) for d in x])
    ax.set_xlabel("PD Decile (1 = Lowest PD, 10 = Highest PD)")
    ax.set_ylabel("Observed Default Rate (%)", color="#4c72b0")
    ax.tick_params(axis="y", labelcolor="#4c72b0")
    ax.grid(axis="y", linestyle=":", alpha=0.3)

    ax2 = ax.twinx()
    line = ax2.plot(
        x,
        mean_ex_pct,
        color="#dd8452",
        marker="o",
        linewidth=2.0,
        label="Mean excess return (%)",
    )
    ax2.axhline(0.0, color="gray", linestyle=":", linewidth=1.0)
    ax2.set_ylabel("Mean Excess Return (%)", color="#dd8452")
    ax2.tick_params(axis="y", labelcolor="#dd8452")

    handles = [bars, line[0]]
    labels = ["Observed default rate (%)", "Mean excess return (%)"]

    if pd_cutoff is not None and np.isfinite(pd_cutoff):
        x_cut = _cutoff_x_position(decile_df, float(pd_cutoff))
        cut_line = ax.axvline(
            x_cut,
            color="black",
            linestyle="--",
            linewidth=1.4,
            label=f"PD cutoff ({pd_cutoff:.3f})",
        )
        handles.append(cut_line)
        labels.append(f"PD cutoff ({pd_cutoff:.3f})")

    ax.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=len(handles),
        frameon=False,
        fontsize=8.5,
        columnspacing=1.0,
        handletextpad=0.4,
    )
    if title:
        ax.set_title(title, pad=26)
    return ax


def _format_raw_val(val) -> str:
    if pd.isna(val):
        return "NaN"
    if isinstance(val, (float, np.floating)):
        if float(val).is_integer() and abs(val) < 1e9:
            return f"{int(val)}"
        return f"{val:.3g}"
    if isinstance(val, (int, np.integer)):
        return f"{int(val)}"
    return str(val)


def plot_shap_waterfall(
    shap_res: OriginalShapResult,
    row_pos: int,
    *,
    top_k: int = 10,
    title: str = "",
    ax=None,
):
    """Plot horizontal SHAP waterfall from ``base_value`` through top-K features to final prediction."""
    row_shap = shap_res.values.iloc[row_pos]
    row_raw = shap_res.raw_features.iloc[row_pos]
    order = row_shap.abs().sort_values(ascending=False).index.tolist()

    top_feats = order[:top_k]
    rest_feats = order[top_k:]

    items: list[tuple[str, float]] = []
    for feat in top_feats:
        raw_str = _format_raw_val(row_raw[feat]) if feat in row_raw.index else "?"
        items.append((f"{feat} = {raw_str}", float(row_shap[feat])))
    if rest_feats:
        items.append((f"other features ({len(rest_feats)})", float(row_shap[rest_feats].sum())))

    ax = _ensure_ax(ax, figsize=(8.0, max(4.2, 0.42 * (len(items) + 2) + 1.2)))

    # Plot top-to-bottom: Base -> contributions -> Final
    labels = ["Base E[f(x)]"] + [lbl for lbl, _ in items] + ["Final f(x)"]
    n_bars = len(labels)
    y_positions = np.arange(n_bars)[::-1]

    base = float(shap_res.base_value)
    final_val = float(base + row_shap.sum())

    # Base bar and Final bar as reference markers around base/final
    running = base
    starts = [0.0]
    widths = [0.0]
    colors = ["#7f7f7f"]
    for _, contrib in items:
        starts.append(running if contrib >= 0.0 else running + contrib)
        widths.append(abs(contrib))
        colors.append("#d62728" if contrib >= 0.0 else "#1f77b4")
        running += contrib
    starts.append(0.0)
    widths.append(0.0)
    colors.append("#333333")

    # Draw contribution bars
    for idx in range(1, n_bars - 1):
        contrib = items[idx - 1][1]
        ax.barh(
            y_positions[idx],
            widths[idx],
            left=starts[idx],
            height=0.62,
            color=colors[idx],
            alpha=0.88,
        )
        sign_str = f"{contrib:+.3f}"
        text_x = (starts[idx] + widths[idx]) if contrib >= 0.0 else starts[idx]
        ha = "left" if contrib >= 0.0 else "right"
        pad = " " if contrib >= 0.0 else ""
        pad_r = "" if contrib >= 0.0 else " "
        ax.text(text_x, y_positions[idx], f"{pad}{sign_str}{pad_r}", va="center", ha=ha, fontsize=8)

    ax.axvline(base, color="#7f7f7f", linestyle=":", linewidth=1.1)
    ax.axvline(final_val, color="#222222", linestyle="--", linewidth=1.2)
    ax.plot(base, y_positions[0], marker="o", color="#555555", markersize=6)
    ax.text(base, y_positions[0], f"  {base:.3f}", va="center", ha="left", fontsize=8.5, fontweight="bold")
    ax.plot(final_val, y_positions[-1], marker="o", color="#111111", markersize=6)

    if shap_res.unit == "log_odds":
        prob = float(1.0 / (1.0 + np.exp(-final_val)))
        final_annot = f"  {final_val:.3f} (PD={prob:.3f})"
    else:
        final_annot = f"  {final_val:.3f} (PD={final_val:.3f})"
    ax.text(final_val, y_positions[-1], final_annot, va="center", ha="left", fontsize=8.5, fontweight="bold")

    # Expand x-limits slightly so annotations fit inside the axes
    all_x = [base, final_val] + [s for s in starts[1:-1]] + [s + w for s, w in zip(starts[1:-1], widths[1:-1])]
    x_min, x_max = min(all_x), max(all_x)
    span = max(x_max - x_min, 0.2)
    ax.set_xlim(x_min - 0.18 * span, x_max + 0.30 * span)

    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel(f"Model output ({shap_res.unit})")
    if title:
        ax.set_title(title)
    else:
        ax.set_title(f"{shap_res.model_type} SHAP Waterfall (row={row_pos})")
    ax.grid(axis="x", linestyle=":", alpha=0.3)
    return ax
