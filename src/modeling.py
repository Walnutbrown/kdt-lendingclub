"""Stage-3 modeling: leak-safe feature pipeline, candidate grid, expanding-CV fold runner,
final refit with q-quantile PD cutoff, and frozen-policy evaluation (Test/OOT, run only after approval)."""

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
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_audit import PLAN_A_EXPANDING_CV_FOLDS
from src.preprocessing import ALL_EVAL_ONLY_COLS, get_feature_columns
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
MAX_ABS_CORR: float = 0.995  # same "near-duplicate" threshold as the Fold 1 Train EDA (notebook 01, 4-1)
# Dropped before the pipeline: raw dates (replaced by credit_history_months), FICO bounds (-> fico_avg),
# grade (a deterministic function of sub_grade, which becomes ordinal), high-cardinality zip_code
# (addr_state carries region), all-null co-applicant date string.
SUB_GRADE_ORDINAL: dict[str, float] = {f"{g}{n}": float(i * 5 + n) for i, g in enumerate("ABCDEFG") for n in range(1, 6)}
RAW_DROP_COLS: tuple[str, ...] = (
    "earliest_cr_line",
    "grade",
    "sec_app_earliest_cr_line",
    "fico_range_low",
    "fico_range_high",
    "zip_code",
)


def build_model_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Stateless origination-time feature frame built only from ``get_feature_columns`` columns.

    ``issue_d`` (eval-only, known at origination) is used only to derive ``credit_history_months``
    and is not passed as a feature. Categories become object (NaN kept) for one-hot encoding.
    """
    feat = get_feature_columns(df.columns)
    X = df[feat].copy()
    issue = pd.to_datetime(df["issue_d"])
    ecl = pd.to_datetime(X["earliest_cr_line"])
    X["credit_history_months"] = ((issue.dt.year - ecl.dt.year) * 12 + (issue.dt.month - ecl.dt.month)).astype("float64")
    X["fico_avg"] = (X["fico_range_low"] + X["fico_range_high"]) / 2.0
    emp = X["emp_length"].astype("string")
    X["emp_length"] = pd.to_numeric(
        emp.str.replace("< 1", "0", regex=False).str.extract(r"(\d+)")[0], errors="coerce"
    ).astype("float64")
    X["term_m"] = X["term_m"].astype("float64")
    X["sub_grade"] = X["sub_grade"].astype("string").map(SUB_GRADE_ORDINAL).astype("float64")  # A1=1 ... G5=35
    X = X.drop(columns=[c for c in RAW_DROP_COLS if c in X.columns])
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].astype(object).where(X[c].notna(), np.nan)
    leaked = sorted(set(X.columns) & ALL_EVAL_ONLY_COLS)
    assert not leaked, f"Evaluation-only columns reached model input: {leaked}"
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


class DropCorrelatedColumns(BaseEstimator, TransformerMixin):
    """Drop near-duplicate numeric columns: for each pair with fit-data |Pearson corr| >= ``threshold``,
    the later column (in input order) is dropped. Correlations come from fit data only."""

    def __init__(self, threshold: float = MAX_ABS_CORR):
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


class ClipLogTransform(BaseEstimator, TransformerMixin):
    """Clip each column to fit-data quantiles, then log1p non-negative right-skewed (skew > threshold) columns.

    Binary columns (e.g. missing indicators) are left as is. All bounds and column choices come from fit data.
    """

    def __init__(self, lower: float = 0.01, upper: float = 0.99, skew_threshold: float = 1.0):
        self.lower = lower
        self.upper = upper
        self.skew_threshold = skew_threshold

    def fit(self, X, y=None):
        X = np.asarray(X, dtype="float64")
        self.lo_ = np.nanquantile(X, self.lower, axis=0)
        self.hi_ = np.nanquantile(X, self.upper, axis=0)
        Xc = np.clip(X, self.lo_, self.hi_)
        binary = np.array([np.unique(col[~np.isnan(col)]).size <= 2 for col in Xc.T])
        mean, std = np.nanmean(Xc, axis=0), np.nanstd(Xc, axis=0)
        with np.errstate(divide="ignore", invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # constant columns (std 0) give all-NaN skew -> not logged
            skew = np.nanmean(((Xc - mean) / std) ** 3, axis=0)
        self.log_mask_ = (~binary) & (np.nanmin(Xc, axis=0) >= 0) & (np.nan_to_num(skew) > self.skew_threshold)
        return self

    def transform(self, X):
        Xc = np.clip(np.asarray(X, dtype="float64"), self.lo_, self.hi_)
        Xc[:, self.log_mask_] = np.log1p(Xc[:, self.log_mask_])
        return Xc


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
    """Preprocessor + classifier. LR: indicator+median+clip/log1p+scale; RF: indicator+median; XGB: NaN passthrough."""
    if model_type == "lc_subgrade":
        return Pipeline([("clf", SubGradeRateClassifier())])
    num = make_column_selector(dtype_include="number")
    cat = make_column_selector(dtype_exclude="number")
    onehot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    impute = SimpleImputer(strategy="median", add_indicator=True)
    if model_type == "logistic":
        num_branch = make_pipeline(impute, ClipLogTransform(), StandardScaler())
        # lbfgs for pure L2 (fast, exact); saga is the only solver supporting L1 / elastic-net.
        solver = "lbfgs" if params.get("l1_ratio", 0.0) == 0.0 else "saga"
        clf = LogisticRegression(solver=solver, random_state=SEED, **params)
    elif model_type == "random_forest":
        num_branch = impute
        clf = RandomForestClassifier(random_state=SEED, n_jobs=-1, **params)
    elif model_type == "xgboost":
        from xgboost import XGBClassifier

        num_branch = "passthrough"
        clf = XGBClassifier(random_state=SEED, n_jobs=-1, tree_method="hist", eval_metric="logloss", **params)
    else:
        raise ValueError(f"Unknown model_type: {model_type!r}")
    pre = ColumnTransformer([("num", num_branch, num), ("cat", onehot, cat)], verbose_feature_names_out=False)
    return Pipeline([("drop_sparse", DropSparseColumns()), ("drop_corr", DropCorrelatedColumns()), ("pre", pre), ("clf", clf)])


def _grid(fixed: dict, **axes: Sequence) -> list[dict]:
    keys = list(axes)
    return [{**fixed, **dict(zip(keys, vals))} for vals in itertools.product(*axes.values())]


CANDIDATE_GRID: dict[str, list[dict]] = {
    # Ridge only: saga (L1 / elastic-net) did not converge in 2000 iterations and gave no logloss gain.
    "logistic": _grid({"max_iter": LOGISTIC_MAX_ITER}, C=[0.01, 0.1, 1.0], l1_ratio=[0.0]),
    # Window shifted one step past the v1 corner (max_depth=5, n_estimators=600); v1 showed depth 3 / 300 trees worse.
    # min_child_weight 1 vs 10 differed by <0.0002 in v1, so it is fixed at 10.
    "xgboost": _grid(
        {"learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 10},
        max_depth=[5, 6], n_estimators=[600, 900],
    ),
    # Window shifted one step past the v1 corner (max_depth=16, min_samples_leaf=50); v1 showed depth 8 / leaf 200 worse.
    "random_forest": _grid(
        {"n_estimators": 300, "max_features": "sqrt", "max_samples": 0.5},
        max_depth=[16, 24], min_samples_leaf=[25, 50],
    ),
    "lc_subgrade": [{}],
}


def grid_edge_params(model_type: str, params: dict, grid: Sequence[dict] | None = None) -> list[str]:
    """Names of tuned axes (>1 value in the grid) where ``params`` sits at the smallest or largest value.

    ``None`` (no limit, e.g. RF ``max_depth``) counts as the largest value.
    """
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


def run_cv(
    dev_df: pd.DataFrame,
    model_type: str,
    params: dict,
    *,
    X: pd.DataFrame | None = None,
    folds: Sequence[dict[str, str]] = PLAN_A_EXPANDING_CV_FOLDS,
) -> FoldRunResult:
    """Fit preprocessing+model on each fold's Train only; predict fold Validation (OOF) and fold Train."""
    X = build_model_frame(dev_df) if X is None else X
    y = dev_df["target_default"].to_numpy()
    oof_parts, train_pd, rows = [], {}, []
    for fold in folds:
        tr, va = fold_masks(dev_df["issue_ym"], fold)
        if tr.any() and va.any() and (dev_df["issue_ym"][tr].max() >= dev_df["issue_ym"][va].min()):
            raise AssertionError(f"{fold['fold']}: Train overlaps Validation in time.")
        model = build_pipeline(model_type, params).fit(X[tr], y[tr])
        p_val = model.predict_proba(X[va])[:, 1]
        train_pd[fold["fold"]] = model.predict_proba(X[tr])[:, 1]
        oof_parts.append(pd.DataFrame({"fold": fold["fold"], "pd": p_val}, index=dev_df.index[va]))
        rows.append({
            "fold": fold["fold"], "n_train": int(tr.sum()), "n_val": int(va.sum()),
            "logloss": log_loss(y[va], p_val, labels=[0, 1]), "auc": roc_auc_score(y[va], p_val),
            "n_iter": int(np.max(model[-1].n_iter_)) if model_type == "logistic" else np.nan,
        })
    oof = pd.concat(oof_parts)
    if oof.index.duplicated().any():
        raise AssertionError("A loan received more than one OOF PD.")
    return FoldRunResult(model_type, params, oof, train_pd, pd.DataFrame(rows))


def summarize_cv(results: Sequence[FoldRunResult]) -> pd.DataFrame:
    """One row per config: mean and per-fold logloss / AUC."""
    rows = []
    for r in results:
        m = r.fold_metrics
        row = {"model_type": r.model_type, "params": json.dumps(r.params, sort_keys=True),
               "mean_logloss": m["logloss"].mean(), "mean_auc": m["auc"].mean()}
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
    """``cutoff = quantile(train_pd, q)``; approve ``PD <= cutoff`` (same rule as select_sharpe_optimal_approval_rate)."""
    cutoff = float(np.quantile(np.asarray(train_pd, dtype="float64"), q))
    return cutoff, np.asarray(val_pd, dtype="float64") <= cutoff


def holdout_fold_check(
    run: FoldRunResult, excess_return: pd.Series, holdout_fold: str
) -> tuple[ApprovalRateSelection, PortfolioMetrics]:
    """Selection-bias check: pick q on the other folds only, then apply it to ``holdout_fold``."""
    oof = run.oof
    sel_mask = (oof["fold"] != holdout_fold).to_numpy()
    sel = select_sharpe_optimal_approval_rate(
        oof["pd"][sel_mask], excess_return.loc[oof.index[sel_mask]], oof["fold"][sel_mask],
        {f: p for f, p in run.train_pd_by_fold.items() if f != holdout_fold},
    )
    hold = oof.loc[~sel_mask]
    _, approved = approve_by_train_quantile(hold["pd"].to_numpy(), run.train_pd_by_fold[holdout_fold], sel.approval_rate)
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


def fit_final_policy(dev_df: pd.DataFrame, model_type: str, params: dict, q: float) -> FinalPolicy:
    """Refit on all development loans; PD cutoff = q-quantile of the refit model's development PD."""
    X = build_model_frame(dev_df)
    pipe = build_pipeline(model_type, params).fit(X, dev_df["target_default"].to_numpy())
    cutoff, _ = approve_by_train_quantile(np.array([]), pipe.predict_proba(X)[:, 1], q)
    ym = dev_df["issue_ym"].astype(str)
    return FinalPolicy(pipe, model_type, dict(params), float(q), cutoff, (ym.min(), ym.max()), len(dev_df))


def save_final_policy(policy: FinalPolicy, out_dir: Path) -> tuple[Path, Path]:
    """Write ``final_policy.joblib`` (pipeline incl. preprocessor, q, cutoff) and ``final_policy_meta.json``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path, meta_path = out_dir / "final_policy.joblib", out_dir / "final_policy_meta.json"
    joblib.dump({"pipeline": policy.pipeline, "approval_rate_q": policy.approval_rate_q,
                 "pd_cutoff": policy.pd_cutoff}, model_path)
    meta = {
        "model_type": policy.model_type, "params": policy.params, "seed": SEED,
        "approval_rate_q": policy.approval_rate_q, "pd_cutoff": policy.pd_cutoff,
        "train_period": list(policy.train_period), "n_train": policy.n_train,
        "dropped_sparse_columns": policy.pipeline.named_steps["drop_sparse"].dropped_columns_,
        "dropped_correlated_columns": policy.pipeline.named_steps["drop_corr"].dropped_columns_,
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
    pipeline: Pipeline, pd_cutoff: float, df: pd.DataFrame, *, n_bootstrap: int = 1000
) -> FrozenPolicyResult:
    """Apply a frozen (pipeline, PD cutoff) once to an evaluation period (Test / OOT-36m).

    No refitting: only ``predict_proba``. Run on real Test/OOT data only after user approval.
    """
    pd_eval = pipeline.predict_proba(build_model_frame(df))[:, 1]
    approved = pd_eval <= pd_cutoff
    ret = compute_loan_mirr(df)
    metrics = evaluate_portfolio_policy(ret["excess_return"], approved, mirr=ret["mirr"],
                                        target_default=df["target_default"])
    ci = block_bootstrap_sharpe_ci(ret["excess_return"], df["issue_ym"], approved, n_bootstrap=n_bootstrap)
    loans = pd.DataFrame({"pd": pd_eval, "approved": approved, "excess_return": ret["excess_return"].to_numpy()},
                         index=df.index)
    return FrozenPolicyResult(metrics, ci, float(roc_auc_score(df["target_default"], pd_eval)), loans)
