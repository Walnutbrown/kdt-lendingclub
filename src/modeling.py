"""Stage-3 modeling: Pure-Borrower feature frame, model-specific leak-safe pipelines,
expanding-CV fold runner, final refit with q-quantile PD cutoff, and frozen-policy evaluation."""

from __future__ import annotations

import itertools
import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_audit import LC_PRICING_COLS, PLAN_A_EXPANDING_CV_FOLDS
from src.preprocessing import (
    INCLUDE_LC_PRICING_FEATURES,
    _active_eval_only_cols,
    get_feature_columns,
)
from src.returns import (
    ApprovalRateSelection,
    BootstrapCI,
    PortfolioMetrics,
    block_bootstrap_sharpe_ci,
    compute_loan_mirr,
    evaluate_portfolio_policy,
    select_sharpe_optimal_approval_rate,
)

SEED: int = 42
MAX_MISSING_RATE: float = 0.95
LOGISTIC_MAX_ITER: int = 2000
LOGISTIC_MAX_VIF: float = 10.0

SUB_GRADE_ORDINAL: dict[str, float] = {
    f"{g}{n}": float(i * 5 + n) for i, g in enumerate("ABCDEFG") for n in range(1, 6)
}


def build_model_frame(
    df: pd.DataFrame,
    *,
    include_lc_pricing: bool | None = None,
) -> pd.DataFrame:
    """Stateless origination-time feature frame built strictly from ``get_feature_columns``.

    - Default mode (``INCLUDE_LC_PRICING_FEATURES=False``): excludes LendingClub's endogenous
      pricing/rating outputs (``grade``, ``sub_grade``, ``int_rate``, ``installment``) so models
      act as independent credit scorecards evaluated head-to-head against ``lc_subgrade``.
    - Pre-modeling structural drops and lossless merges (``fico_avg``, ``credit_history_months``)
      are produced in Stage-2 Parquet creation; fallback derivation is kept here for raw/test frames.
    """
    use_pricing = INCLUDE_LC_PRICING_FEATURES if include_lc_pricing is None else include_lc_pricing
    feat = get_feature_columns(df.columns, include_lc_pricing=use_pricing)
    X = df[feat].copy()

    # Fallback stateless merges when called on unmerged DataFrames (e.g. unit tests)
    if "credit_history_months" not in X.columns and "earliest_cr_line" in df.columns and "issue_d" in df.columns:
        issue = pd.to_datetime(df["issue_d"])
        ecl = pd.to_datetime(df["earliest_cr_line"])
        X["credit_history_months"] = (
            (issue.dt.year - ecl.dt.year) * 12 + (issue.dt.month - ecl.dt.month)
        ).astype("float64")
    if "fico_avg" not in X.columns and {"fico_range_low", "fico_range_high"} <= set(df.columns):
        X["fico_avg"] = ((df["fico_range_low"] + df["fico_range_high"]) / 2.0).astype("float64")

    if "emp_length" in X.columns:
        emp = X["emp_length"].astype("string")
        X["emp_length"] = pd.to_numeric(
            emp.str.replace("< 1", "0", regex=False).str.extract(r"(\d+)")[0], errors="coerce"
        ).astype("float64")
    if "term_m" in X.columns:
        X["term_m"] = X["term_m"].astype("float64")
    if "sub_grade" in X.columns:
        X["sub_grade"] = X["sub_grade"].astype("string").map(SUB_GRADE_ORDINAL).astype("float64")

    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].astype(object).where(X[c].notna(), np.nan)

    eval_blocked = _active_eval_only_cols(use_pricing)
    leaked = sorted(set(X.columns) & eval_blocked)
    assert not leaked, f"Evaluation/held-out columns reached model input: {leaked}"
    if not use_pricing:
        assert set(X.columns).isdisjoint(LC_PRICING_COLS), "LC pricing columns leaked into Pure Borrower frame."
    return X


class DropSparseColumns(BaseEstimator, TransformerMixin):
    """Drop columns whose fit-data missing rate exceeds ``max_missing`` or that have <= 1 distinct value."""

    def __init__(self, max_missing: float = MAX_MISSING_RATE):
        self.max_missing = max_missing

    def fit(self, X: pd.DataFrame, y=None):
        miss = X.isna().mean()
        nunique = X.nunique(dropna=True)
        self.keep_columns_ = [c for c in X.columns if miss[c] <= self.max_missing and nunique[c] > 1]
        self.dropped_columns_ = [c for c in X.columns if c not in self.keep_columns_]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.keep_columns_]


class RecencyDecayTransform(BaseEstimator, TransformerMixin):
    """Map structural-missing elapsed-month columns (``mths_since_*``) to hazard ``1 / (1 + mths)``.

    In LendingClub bureau data, ``NaN`` on ``mths_since_*`` means the adverse/inquiry event never
    occurred (lowest hazard -> ``0.0``), while ``0`` months means an immediate event (``1.0``).
    Used for Logistic Regression and Random Forest where median imputation would invert rank order;
    not used for XGBoost, which learns optimal split directions for ``NaN`` natively.
    """

    def __init__(self, prefix: str = "mths_since_"):
        self.prefix = prefix

    def fit(self, X: pd.DataFrame, y=None):
        self.recency_columns_ = [
            c for c in X.columns if c.startswith(self.prefix) and pd.api.types.is_numeric_dtype(X[c])
        ]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.recency_columns_:
            return X
        out = X.copy()
        for c in self.recency_columns_:
            arr = pd.to_numeric(out[c], errors="coerce").to_numpy(dtype="float64")
            out[c] = np.where(np.isnan(arr), 0.0, 1.0 / (1.0 + np.maximum(arr, 0.0)))
        return out


class ClipLogTransform(BaseEstimator, TransformerMixin):
    """Zero-inflation-safe upper/lower clipping + log1p for right-skewed non-negative columns (Logistic only).

    - Non-negative columns keep natural lower bound ``0.0`` (signed columns use fit-data ``lower`` quantile).
    - Upper bound uses fit-data ``upper`` quantile; if ``hi <= lo`` (rare delinquency/lien variables where
      >=99% of borrowers are ``0``), falls back to the ``upper`` quantile of strictly positive fit values
      so severe delinquency signals are never collapsed to all-zero constants.
    - Non-binary, non-negative columns with post-clip fit skewness > ``skew_threshold`` receive ``log1p``.
    """

    def __init__(self, lower: float = 0.01, upper: float = 0.99, skew_threshold: float = 1.0):
        self.lower = lower
        self.upper = upper
        self.skew_threshold = skew_threshold

    def fit(self, X, y=None):
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        arr = np.asarray(X, dtype="float64")
        col_min = np.nanmin(arr, axis=0)
        q_lo = np.nanquantile(arr, self.lower, axis=0)
        self.lo_ = np.where(col_min >= 0.0, 0.0, q_lo)
        self.hi_ = np.nanquantile(arr, self.upper, axis=0).astype("float64")
        for j in range(arr.shape[1]):
            if self.hi_[j] <= self.lo_[j]:
                pos = arr[:, j][(~np.isnan(arr[:, j])) & (arr[:, j] > self.lo_[j])]
                if pos.size > 0:
                    self.hi_[j] = float(np.quantile(pos, self.upper))

        Xc = np.clip(arr, self.lo_, self.hi_)
        binary = np.array([np.unique(col[~np.isnan(col)]).size <= 2 for col in Xc.T])
        mean, std = np.nanmean(Xc, axis=0), np.nanstd(Xc, axis=0)
        with np.errstate(divide="ignore", invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            skew = np.nanmean(((Xc - mean) / std) ** 3, axis=0)
        self.log_mask_ = (~binary) & (np.nanmin(Xc, axis=0) >= 0.0) & (np.nan_to_num(skew) > self.skew_threshold)
        return self

    def transform(self, X):
        Xc = np.clip(np.asarray(X, dtype="float64"), self.lo_, self.hi_)
        Xc[:, self.log_mask_] = np.log1p(Xc[:, self.log_mask_])
        if hasattr(X, "columns"):
            return pd.DataFrame(Xc, index=X.index, columns=X.columns)
        return Xc

    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        if hasattr(self, "feature_names_in_"):
            return self.feature_names_in_
        return np.asarray([f"x{i}" for i in range(len(self.lo_))], dtype=object)


class DropHighVIFColumns(BaseEstimator, TransformerMixin):
    """Iteratively drop numeric columns with fit-data VIF > ``max_vif`` (Logistic Regression only).

    Catches both pairwise near-duplicates (e.g. ``tot_cur_bal`` vs ``tot_hi_cred_lim``, duplicate
    missingness indicators) and multi-term linear identities (e.g. ``total_acc ≈ num_rev_accts +
    num_il_tl + mort_acc``). Tree models do not use this step because splits are unaffected by VIF.
    """

    def __init__(self, max_vif: float = LOGISTIC_MAX_VIF):
        self.max_vif = max_vif

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype="float64")
        n_cols = arr.shape[1]
        names = (
            [str(c) for c in X.columns]
            if hasattr(X, "columns")
            else [f"x{i}" for i in range(n_cols)]
        )
        self.feature_names_in_ = np.asarray(names, dtype=object)

        # Drop any zero-variance columns first so correlation matrix is well-defined
        stds = np.std(arr, axis=0)
        keep: list[int] = [j for j in range(n_cols) if stds[j] > 0.0]
        dropped: list[tuple[str, float]] = [
            (names[j], 0.0) for j in range(n_cols) if stds[j] <= 0.0
        ]

        while len(keep) > 1:
            sub = arr[:, keep]
            corr = np.corrcoef(sub, rowvar=False)
            # Guard against exact duplicate columns (|r| == 1 -> singular correlation matrix)
            abs_corr = np.abs(corr)
            np.fill_diagonal(abs_corr, 0.0)
            if abs_corr.max() >= 1.0 - 1e-12:
                i_idx, j_idx = np.unravel_index(int(np.argmax(abs_corr)), abs_corr.shape)
                drop_pos = max(int(i_idx), int(j_idx))
                dropped.append((names[keep[drop_pos]], float("inf")))
                keep.pop(drop_pos)
                continue

            vifs = np.diag(np.linalg.pinv(corr))
            worst_pos = int(np.argmax(vifs))
            worst_vif = float(vifs[worst_pos])
            if worst_vif <= self.max_vif:
                break
            dropped.append((names[keep[worst_pos]], worst_vif))
            keep.pop(worst_pos)

        self.keep_indices_ = np.asarray(keep, dtype=int)
        self.keep_columns_ = [names[j] for j in keep]
        self.dropped_vifs_ = dropped
        self.dropped_columns_ = [name for name, _ in dropped]
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype="float64")
        return arr[:, self.keep_indices_]

    def get_feature_names_out(self, input_features=None):
        names = (
            [str(c) for c in input_features]
            if input_features is not None
            else list(self.feature_names_in_)
        )
        return np.asarray([names[j] for j in self.keep_indices_], dtype=object)


class DropCorrelatedColumns(BaseEstimator, TransformerMixin):
    """Drop near-duplicate numeric columns with fit-data |Pearson corr| >= ``threshold``."""

    def __init__(self, threshold: float = 0.995):
        self.threshold = threshold

    def fit(self, X: pd.DataFrame, y=None):
        num = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
        corr = X[num].corr().abs().to_numpy()
        drop: set[str] = set()
        self.dropped_pairs_ = []
        for i, a in enumerate(num):
            if a in drop:
                continue
            for j in range(i + 1, len(num)):
                if num[j] not in drop and corr[i, j] >= self.threshold:
                    drop.add(num[j])
                    self.dropped_pairs_.append((a, num[j], float(corr[i, j])))
        self.dropped_columns_ = [c for c in X.columns if c in drop]
        self.keep_columns_ = [c for c in X.columns if c not in drop]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.keep_columns_]


class SubGradeRateClassifier(BaseEstimator):
    """Benchmark: PD = fit-data default rate of the loan's ``sub_grade`` (unseen -> overall fit-data rate)."""

    def fit(self, X: pd.DataFrame, y):
        y = pd.Series(np.asarray(y, dtype="float64"), index=X.index)
        self.rates_ = y.groupby(X["sub_grade"].astype(str)).mean().to_dict()
        self.overall_rate_ = float(y.mean())
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = X["sub_grade"].astype(str).map(self.rates_).fillna(self.overall_rate_).to_numpy(dtype="float64")
        return np.column_stack([1.0 - p, p])


# Benchmarks are reported alongside candidates but are not eligible for final selection.
BENCHMARK_MODELS: frozenset[str] = frozenset({"lc_subgrade"})


def build_pipeline(model_type: str, params: dict) -> Pipeline:
    """Build model-specific leak-safe preprocessing + classifier pipeline.

    - ``logistic``: DropSparse -> RecencyDecay(mths_since_*) -> [Median+Indicator -> ClipLog -> VIF<=10 -> Scale] + OneHot
    - ``random_forest``: DropSparse -> RecencyDecay(mths_since_*) -> [Median+Indicator] + OneHot (multicollinearity kept)
    - ``xgboost``: DropSparse -> [NaN passthrough] + OneHot (native missing splits; multicollinearity kept)
    """
    if model_type == "lc_subgrade":
        return Pipeline([("clf", SubGradeRateClassifier())])

    num = make_column_selector(dtype_include="number")
    cat = make_column_selector(dtype_exclude="number")
    onehot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    impute = SimpleImputer(strategy="median", add_indicator=True)

    if model_type == "logistic":
        impute_df = SimpleImputer(strategy="median", add_indicator=True).set_output(transform="pandas")
        num_branch = Pipeline(
            [
                ("impute", impute_df),
                ("clip_log", ClipLogTransform()),
                ("drop_vif", DropHighVIFColumns(max_vif=LOGISTIC_MAX_VIF)),
                ("scale", StandardScaler()),
            ]
        )
        solver = "lbfgs" if params.get("l1_ratio", 0.0) == 0.0 else "saga"
        clf = LogisticRegression(solver=solver, random_state=SEED, **params)
        pre = ColumnTransformer(
            [("num", num_branch, num), ("cat", onehot, cat)], verbose_feature_names_out=False
        )
        return Pipeline(
            [
                ("drop_sparse", DropSparseColumns()),
                ("recency", RecencyDecayTransform()),
                ("pre", pre),
                ("clf", clf),
            ]
        )

    if model_type == "random_forest":
        clf = RandomForestClassifier(random_state=SEED, n_jobs=-1, **params)
        pre = ColumnTransformer(
            [("num", impute, num), ("cat", onehot, cat)], verbose_feature_names_out=False
        )
        return Pipeline(
            [
                ("drop_sparse", DropSparseColumns()),
                ("recency", RecencyDecayTransform()),
                ("pre", pre),
                ("clf", clf),
            ]
        )

    if model_type == "xgboost":
        from xgboost import XGBClassifier

        clf = XGBClassifier(
            random_state=SEED, n_jobs=-1, tree_method="hist", eval_metric="logloss", **params
        )
        pre = ColumnTransformer(
            [("num", "passthrough", num), ("cat", onehot, cat)], verbose_feature_names_out=False
        )
        return Pipeline([("drop_sparse", DropSparseColumns()), ("pre", pre), ("clf", clf)])

    raise ValueError(f"Unknown model_type: {model_type!r}")


def _grid(fixed: dict, **axes: Sequence) -> list[dict]:
    keys = list(axes)
    return [{**fixed, **dict(zip(keys, vals))} for vals in itertools.product(*axes.values())]


CANDIDATE_GRID: dict[str, list[dict]] = {
    "logistic": _grid({"max_iter": LOGISTIC_MAX_ITER}, C=[0.001, 0.01, 0.1, 1.0], l1_ratio=[0.0]),
    "xgboost": _grid(
        {"learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 10},
        max_depth=[3, 4, 5, 6],
        n_estimators=[300, 450, 600, 800],
    ),
    "random_forest": _grid(
        {"n_estimators": 300, "max_features": "sqrt", "max_samples": 0.5},
        max_depth=[16, 24, None],
        min_samples_leaf=[10, 25, 50],
    ),
    "lc_subgrade": [{}],
}


def grid_edge_params(model_type: str, params: dict, grid: Sequence[dict] | None = None) -> list[str]:
    """Names of tuned axes (>1 value in the grid) where ``params`` sits at the smallest or largest value."""
    grid = CANDIDATE_GRID[model_type] if grid is None else grid
    order = lambda v: (v is None, v)  # noqa: E731
    edges = []
    for key in grid[0]:
        values = sorted({g[key] for g in grid}, key=order)
        if len(values) > 1 and params[key] in (values[0], values[-1]):
            edges.append(key)
    return edges


@dataclass
class FoldRunResult:
    """OOF Validation PD (one row per loan) and in-sample fold Train PD for one candidate config."""

    model_type: str
    params: dict
    oof: pd.DataFrame  # index = dev_df index; columns: fold, pd
    train_pd_by_fold: dict[str, np.ndarray]
    fold_metrics: pd.DataFrame  # fold, n_train, n_val, logloss, auc, n_iter (logistic only)


def fold_masks(issue_ym: pd.Series, fold: dict[str, str]) -> tuple[np.ndarray, np.ndarray]:
    ym = issue_ym.astype(str)
    train = ((ym >= fold["train_start"]) & (ym <= fold["train_end"])).to_numpy()
    val = ((ym >= fold["val_start"]) & (ym <= fold["val_end"])).to_numpy()
    return train, val


def _frame_for_pipeline(
    df: pd.DataFrame,
    model_type: str,
    X: pd.DataFrame | None = None,
    *,
    include_lc_pricing: bool | None = None,
) -> pd.DataFrame:
    """Return ``sub_grade`` benchmark input for ``lc_subgrade``, else the model feature frame."""
    if model_type == "lc_subgrade":
        return df[["sub_grade"]].copy()
    return build_model_frame(df, include_lc_pricing=include_lc_pricing) if X is None else X


def run_cv(
    dev_df: pd.DataFrame,
    model_type: str,
    params: dict,
    *,
    X: pd.DataFrame | None = None,
    folds: Sequence[dict[str, str]] = PLAN_A_EXPANDING_CV_FOLDS,
    include_lc_pricing: bool | None = None,
) -> FoldRunResult:
    """Fit preprocessing+model on each fold's Train only; predict fold Validation (OOF) and fold Train."""
    X_in = _frame_for_pipeline(dev_df, model_type, X, include_lc_pricing=include_lc_pricing)
    y = dev_df["target_default"].to_numpy()
    oof_parts, train_pd, rows = [], {}, []
    for fold in folds:
        tr, va = fold_masks(dev_df["issue_ym"], fold)
        if tr.any() and va.any() and (dev_df["issue_ym"][tr].max() >= dev_df["issue_ym"][va].min()):
            raise AssertionError(f"{fold['fold']}: Train overlaps Validation in time.")
        model = build_pipeline(model_type, params).fit(X_in[tr], y[tr])
        p_val = model.predict_proba(X_in[va])[:, 1]
        train_pd[fold["fold"]] = model.predict_proba(X_in[tr])[:, 1]
        oof_parts.append(pd.DataFrame({"fold": fold["fold"], "pd": p_val}, index=dev_df.index[va]))
        rows.append(
            {
                "fold": fold["fold"],
                "n_train": int(tr.sum()),
                "n_val": int(va.sum()),
                "logloss": log_loss(y[va], p_val, labels=[0, 1]),
                "auc": roc_auc_score(y[va], p_val),
                "n_iter": int(np.max(model[-1].n_iter_)) if model_type == "logistic" else np.nan,
            }
        )
    oof = pd.concat(oof_parts)
    if oof.index.duplicated().any():
        raise AssertionError("A loan received more than one OOF PD.")
    return FoldRunResult(model_type, params, oof, train_pd, pd.DataFrame(rows))


def summarize_cv(results: Sequence[FoldRunResult]) -> pd.DataFrame:
    """One row per config: mean and per-fold logloss / AUC."""
    rows = []
    for r in results:
        m = r.fold_metrics
        row = {
            "model_type": r.model_type,
            "params": json.dumps(r.params, sort_keys=True),
            "mean_logloss": m["logloss"].mean(),
            "mean_auc": m["auc"].mean(),
        }
        if r.model_type == "logistic":
            row["max_n_iter"] = int(m["n_iter"].max())
            row["converged"] = bool((m["n_iter"] < r.params["max_iter"]).all())
        row.update({f"logloss_{f}": v for f, v in zip(m["fold"], m["logloss"])})
        row.update({f"auc_{f}": v for f, v in zip(m["fold"], m["auc"])})
        rows.append(row)
    return pd.DataFrame(rows)


def best_by_logloss(results: Sequence[FoldRunResult]) -> dict[str, FoldRunResult]:
    """Per model type, the config with the lowest 4-fold mean logloss."""
    best: dict[str, FoldRunResult] = {}
    for r in results:
        cur = best.get(r.model_type)
        if cur is None or r.fold_metrics["logloss"].mean() < cur.fold_metrics["logloss"].mean():
            best[r.model_type] = r
    return best


def approve_by_train_quantile(val_pd: np.ndarray, train_pd: np.ndarray, q: float) -> tuple[float, np.ndarray]:
    """``cutoff = quantile(train_pd, q)``; approve ``PD <= cutoff``."""
    cutoff = float(np.quantile(np.asarray(train_pd, dtype="float64"), q))
    return cutoff, np.asarray(val_pd, dtype="float64") <= cutoff


def holdout_fold_check(
    run: FoldRunResult, excess_return: pd.Series, holdout_fold: str
) -> tuple[ApprovalRateSelection, PortfolioMetrics]:
    """Selection-bias check: pick q on the other folds only, then apply it to ``holdout_fold``."""
    oof = run.oof
    sel_mask = (oof["fold"] != holdout_fold).to_numpy()
    sel = select_sharpe_optimal_approval_rate(
        oof["pd"][sel_mask],
        excess_return.loc[oof.index[sel_mask]],
        oof["fold"][sel_mask],
        {f: p for f, p in run.train_pd_by_fold.items() if f != holdout_fold},
    )
    hold = oof.loc[~sel_mask]
    _, approved = approve_by_train_quantile(
        hold["pd"].to_numpy(), run.train_pd_by_fold[holdout_fold], sel.approval_rate
    )
    return sel, evaluate_portfolio_policy(excess_return.loc[hold.index], approved)


@dataclass
class FinalPolicy:
    """Refit pipeline on the full development period with a frozen PD cutoff."""

    pipeline: Pipeline
    model_type: str
    params: dict
    approval_rate_q: float
    pd_cutoff: float
    train_period: tuple[str, str]
    n_train: int
    include_lc_pricing_features: bool = INCLUDE_LC_PRICING_FEATURES


def fit_final_policy(
    dev_df: pd.DataFrame,
    model_type: str,
    params: dict,
    q: float,
    *,
    include_lc_pricing: bool | None = None,
) -> FinalPolicy:
    """Refit on all development loans; PD cutoff = q-quantile of the refit model's development PD."""
    use_pricing = bool(INCLUDE_LC_PRICING_FEATURES if include_lc_pricing is None else include_lc_pricing)
    X_in = _frame_for_pipeline(dev_df, model_type, include_lc_pricing=use_pricing)
    pipe = build_pipeline(model_type, params).fit(X_in, dev_df["target_default"].to_numpy())
    cutoff, _ = approve_by_train_quantile(np.array([]), pipe.predict_proba(X_in)[:, 1], q)
    ym = dev_df["issue_ym"].astype(str)
    return FinalPolicy(
        pipe,
        model_type,
        dict(params),
        float(q),
        cutoff,
        (ym.min(), ym.max()),
        len(dev_df),
        include_lc_pricing_features=use_pricing,
    )


def get_pipeline_vif_dropped(pipeline: Pipeline) -> list[tuple[str, float]]:
    """Return ``(feature, vif)`` list dropped by ``DropHighVIFColumns`` if present (Logistic), else ``[]``."""
    pre = pipeline.named_steps.get("pre")
    if pre is None or "num" not in getattr(pre, "named_transformers_", {}):
        return []
    num_branch = pre.named_transformers_["num"]
    if isinstance(num_branch, Pipeline) and "drop_vif" in num_branch.named_steps:
        return list(num_branch.named_steps["drop_vif"].dropped_vifs_)
    return []


def save_final_policy(policy: FinalPolicy, out_dir: Path) -> tuple[Path, Path]:
    """Write ``final_policy.joblib`` (pipeline incl. preprocessor, q, cutoff) and ``final_policy_meta.json``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path, meta_path = out_dir / "final_policy.joblib", out_dir / "final_policy_meta.json"
    joblib.dump(
        {
            "pipeline": policy.pipeline,
            "approval_rate_q": policy.approval_rate_q,
            "pd_cutoff": policy.pd_cutoff,
            "include_lc_pricing_features": policy.include_lc_pricing_features,
        },
        model_path,
    )
    drop_sparse = policy.pipeline.named_steps.get("drop_sparse")
    meta = {
        "model_type": policy.model_type,
        "params": policy.params,
        "seed": SEED,
        "include_lc_pricing_features": policy.include_lc_pricing_features,
        "approval_rate_q": policy.approval_rate_q,
        "pd_cutoff": policy.pd_cutoff,
        "train_period": list(policy.train_period),
        "n_train": policy.n_train,
        "dropped_sparse_columns": list(drop_sparse.dropped_columns_) if drop_sparse is not None else [],
        "logistic_vif_dropped": [
            {"column": col, "vif": vif} for col, vif in get_pipeline_vif_dropped(policy.pipeline)
        ],
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return model_path, meta_path


@dataclass(frozen=True)
class FrozenPolicyResult:
    metrics: PortfolioMetrics
    block_ci: BootstrapCI
    auc: float
    loans: pd.DataFrame  # per loan: pd, approved, excess_return (same index as the evaluated df)


def evaluate_frozen_policy(
    pipeline: Pipeline,
    pd_cutoff: float,
    df: pd.DataFrame,
    *,
    n_bootstrap: int = 1000,
    include_lc_pricing: bool | None = None,
) -> FrozenPolicyResult:
    """Apply a frozen (pipeline, PD cutoff) once to an evaluation period (Test / OOT-36m)."""
    is_subgrade_bench = isinstance(pipeline.named_steps.get("clf"), SubGradeRateClassifier)
    X_eval = (
        df[["sub_grade"]].copy()
        if is_subgrade_bench
        else build_model_frame(df, include_lc_pricing=include_lc_pricing)
    )
    pd_eval = pipeline.predict_proba(X_eval)[:, 1]
    approved = pd_eval <= pd_cutoff
    ret = compute_loan_mirr(df)
    metrics = evaluate_portfolio_policy(
        ret["excess_return"], approved, mirr=ret["mirr"], target_default=df["target_default"]
    )
    ci = block_bootstrap_sharpe_ci(ret["excess_return"], df["issue_ym"], approved, n_bootstrap=n_bootstrap)
    loans = pd.DataFrame(
        {"pd": pd_eval, "approved": approved, "excess_return": ret["excess_return"].to_numpy()},
        index=df.index,
    )
    return FrozenPolicyResult(metrics, ci, float(roc_auc_score(df["target_default"], pd_eval)), loans)
