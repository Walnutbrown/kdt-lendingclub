"""Loan-level MIRR, Treasury excess return, all-loan portfolio Sharpe, and block bootstrap engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

# Charge-off happens ~150 days past due, so recoveries start ~5 months after the last payment.
DEFAULT_RECOVERY_LAG_MONTHS: int = 5


@dataclass(frozen=True)
class PortfolioMetrics:
    """Risk-adjusted metrics of a binary approval policy over ALL loans in the evaluated period.

    Portfolio definition: approved loans earn their ``excess_return``; rejected loans are treated as
    invested in the matched-term issue-date Treasury (``excess_return = 0``). ``mean/std/sharpe`` are
    equal-weighted over all loans. ``approved_*`` fields are approved-only diagnostics.
    """

    n_total: int
    n_approved: int
    approval_rate: float
    mean_excess_return: float
    std_excess_return: float
    sharpe_ratio: float
    approved_mean_excess_return: float
    approved_mean_mirr: float | None = None
    approved_default_rate: float | None = None


@dataclass(frozen=True)
class BootstrapCI:
    """Retraining-free bootstrap confidence interval for portfolio Sharpe ratio."""

    estimate: float
    ci_low: float
    ci_high: float
    se: float
    n_bootstrap: int
    alpha: float
    method: str
    n_clusters: int | None = None


def compute_loan_mirr(
    df: pd.DataFrame,
    *,
    recovery_lag_months: int = DEFAULT_RECOVERY_LAG_MONTHS,
) -> pd.DataFrame:
    """Compute annualized loan-level MIRR and Treasury excess return in float64.

    Cashflow & reinvestment model (verified against LendingClub accounting identity
    ``total_pymnt == total_rec_prncp + total_rec_int + total_rec_late_fee + recoveries``):
    - Initial outflow at ``t = 0``: ``P0 = funded_amnt``.
    - Regular borrower payments ``reg = max(total_pymnt - recoveries, 0)`` follow the amortizing
      schedule: with ``k`` = months from ``issue_d`` to ``last_pymnt_d`` (``m_eff`` edge handling),
      months ``1 .. n`` receive ``installment`` where ``n = min(k - 1, floor(reg / installment))``,
      and month ``k`` receives the remainder ``reg - n * installment`` (prepayment lump or final
      payment). The cashflows sum to ``reg`` exactly.
    - Post-chargeoff net recovery: ``C_rec = max(recoveries - collection_recovery_fee, 0)``,
      received at ``t_rec = min(k + recovery_lag_months, H)`` (``k = 0`` when there was no regular
      payment and ``last_pymnt_d`` is missing).
    - Reinvestment rate: matched US Treasury monthly rate ``r_fm = (1 + rf_rate)^(1/12) - 1``.
    - Evaluation horizon: contractual maturity ``H = max(term_m, m_eff)`` so early prepayments
      and early defaults are evaluated on the same 3y/5y horizon as the matched Treasury bond.
    - Total loss (``FV <= 0``): ``MIRR = -1.0`` (-100% annualized).
    - ``total_return = FV / P0 - 1`` (non-annualized, auxiliary for 36m vs 60m comparison).
    """
    required = {
        "funded_amnt",
        "installment",
        "total_pymnt",
        "recoveries",
        "collection_recovery_fee",
        "issue_d",
        "last_pymnt_d",
        "term_m",
        "rf_rate",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for MIRR calculation: {sorted(missing)}")
    if recovery_lag_months < 0:
        raise ValueError("recovery_lag_months must be non-negative.")

    n = len(df)
    if n == 0:
        return pd.DataFrame(
            {
                "mirr": pd.Series(dtype="float64"),
                "excess_return": pd.Series(dtype="float64"),
                "total_return": pd.Series(dtype="float64"),
                "months_elapsed": pd.Series(dtype="float64"),
                "horizon_months": pd.Series(dtype="float64"),
                "regular_pymnt": pd.Series(dtype="float64"),
                "net_recovery": pd.Series(dtype="float64"),
                "net_total_pymnt": pd.Series(dtype="float64"),
                "edge_case_flag": pd.Series(dtype="string"),
            },
            index=df.index,
        )

    funded_amnt = df["funded_amnt"].to_numpy(dtype="float64")
    total_pymnt = np.nan_to_num(df["total_pymnt"].to_numpy(dtype="float64"), nan=0.0)
    recoveries = np.clip(np.nan_to_num(df["recoveries"].to_numpy(dtype="float64"), nan=0.0), 0.0, None)
    coll_fee = np.clip(
        np.nan_to_num(df["collection_recovery_fee"].to_numpy(dtype="float64"), nan=0.0), 0.0, None
    )
    term_m = df["term_m"].to_numpy(dtype="float64")
    rf_rate = df["rf_rate"].to_numpy(dtype="float64")
    installment = df["installment"].to_numpy(dtype="float64")
    if np.isnan(installment).any() or (installment <= 0).any():
        raise ValueError("installment must be positive and non-null for all loans.")

    if np.isnan(rf_rate).any():
        raise ValueError("rf_rate contains NaN values; Treasury join must be complete before MIRR.")
    if np.isnan(term_m).any() or (term_m <= 0).any():
        raise ValueError("term_m must be positive and non-null for all loans.")

    issue_dt = pd.to_datetime(df["issue_d"], errors="coerce")
    last_dt = pd.to_datetime(df["last_pymnt_d"], errors="coerce")
    if issue_dt.isna().any():
        raise ValueError("issue_d contains unparseable or missing dates.")

    # Raw elapsed months between origination and last borrower payment
    raw_elapsed = (
        (last_dt.dt.year - issue_dt.dt.year) * 12 + (last_dt.dt.month - issue_dt.dt.month)
    ).to_numpy(dtype="float64")

    missing_last = np.isnan(raw_elapsed)
    non_positive_elapsed = (~missing_last) & (raw_elapsed <= 0.0)

    # Regular borrower payments vs net post-chargeoff recoveries
    regular_pymnt = np.clip(total_pymnt - recoveries, 0.0, None)
    net_recovery = np.clip(recoveries - coll_fee, 0.0, None)
    net_total_pymnt = regular_pymnt + net_recovery

    # Effective active payment duration m_eff:
    # - missing last_pymnt_d: 0 if no regular payment, else 1
    # - elapsed <= 0 (same-month payoff/default): clamp to 1 month
    # - normal: raw_elapsed
    m_eff = np.where(
        missing_last,
        np.where(regular_pymnt > 0.0, 1.0, 0.0),
        np.where(non_positive_elapsed, 1.0, raw_elapsed),
    )

    # Horizon H = max(contractual term_m, m_eff)
    horizon_months = np.maximum(term_m, m_eff)

    # Monthly risk-free reinvestment rate
    r_fm = np.power(1.0 + rf_rate, 1.0 / 12.0) - 1.0
    small_r = np.abs(r_fm) < 1e-12

    # Amortizing schedule: n level installments in months 1..n, remainder in month k (= m_eff)
    n_inst = np.where(
        m_eff > 0.0,
        np.clip(np.minimum(m_eff - 1.0, np.floor(regular_pymnt / installment + 1e-9)), 0.0, None),
        0.0,
    )
    remainder = np.where(m_eff > 0.0, regular_pymnt - n_inst * installment, 0.0)

    # Closed-form FV at horizon H: installments as an annuity, remainder compounded from month k
    with np.errstate(divide="ignore", invalid="ignore"):
        annuity_factor = np.where(small_r, n_inst, (np.power(1.0 + r_fm, n_inst) - 1.0) / r_fm)
    fv_reg = installment * annuity_factor * np.power(1.0 + r_fm, horizon_months - n_inst) + remainder * np.power(
        1.0 + r_fm, horizon_months - m_eff
    )

    # Post-chargeoff recovery timing and Future Value at horizon H
    t_rec = np.minimum(m_eff + float(recovery_lag_months), horizon_months)
    fv_rec = net_recovery * np.power(1.0 + r_fm, horizon_months - t_rec)

    fv_total = fv_reg + fv_rec

    valid_principal = (~np.isnan(funded_amnt)) & (funded_amnt > 0.0)
    mirr = np.full(n, np.nan, dtype="float64")
    pos_fv = valid_principal & (fv_total > 0.0)
    zero_fv = valid_principal & (fv_total <= 0.0)

    mirr[pos_fv] = np.power(fv_total[pos_fv] / funded_amnt[pos_fv], 12.0 / horizon_months[pos_fv]) - 1.0
    mirr[zero_fv] = -1.0

    excess_return = mirr - rf_rate
    total_return = np.full(n, np.nan, dtype="float64")
    total_return[pos_fv] = fv_total[pos_fv] / funded_amnt[pos_fv] - 1.0
    total_return[zero_fv] = -1.0

    # Categorize edge cases for transparent auditing
    flags = np.full(n, "normal", dtype=object)
    flags[m_eff < term_m] = "early_prepay_or_default"
    flags[raw_elapsed > term_m] = "extended_past_term"
    flags[non_positive_elapsed] = "zero_or_neg_elapsed"
    flags[missing_last] = "missing_last_pymnt_d"
    flags[zero_fv] = "zero_net_inflow"
    flags[~valid_principal] = "invalid_principal"

    return pd.DataFrame(
        {
            "mirr": mirr.astype("float64"),
            "excess_return": excess_return.astype("float64"),
            "total_return": total_return,
            "months_elapsed": raw_elapsed.astype("float64"),
            "horizon_months": horizon_months.astype("float64"),
            "regular_pymnt": regular_pymnt.astype("float64"),
            "net_recovery": net_recovery.astype("float64"),
            "net_total_pymnt": net_total_pymnt.astype("float64"),
            "edge_case_flag": pd.Series(flags, index=df.index, dtype="string"),
        },
        index=df.index,
    )


def portfolio_excess_returns(
    excess_returns: np.ndarray | pd.Series,
    approved_mask: np.ndarray | pd.Series | None = None,
) -> np.ndarray:
    """Per-loan portfolio excess return over ALL loans: approved -> excess_return, rejected -> 0.0.

    Rejected loans are invested in the matched-term issue-date Treasury, whose excess return is 0.
    Single shared definition used by every Sharpe / bootstrap / threshold function in this module.
    """
    ex = np.asarray(excess_returns, dtype="float64")
    if approved_mask is None:
        return ex
    mask = np.asarray(approved_mask, dtype=bool)
    if len(ex) != len(mask):
        raise ValueError("excess_returns and approved_mask must have the same length.")
    return np.where(mask, ex, 0.0)


def compute_sharpe_ratio(excess_returns: np.ndarray | pd.Series) -> tuple[float, float, float]:
    """Return ``(mean, std, sharpe)`` (equal-weighted, NaN dropped). Sharpe is NaN when std is 0 or n < 2."""
    x = np.asarray(excess_returns, dtype="float64")
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 2:
        mean_val = float(x[0]) if n == 1 else float("nan")
        return mean_val, float("nan"), float("nan")
    mean_val = float(np.mean(x))
    std_val = float(np.std(x, ddof=1))
    if np.isclose(std_val, 0.0):
        return mean_val, std_val, float("nan")
    return mean_val, std_val, mean_val / std_val


def evaluate_portfolio_policy(
    excess_returns: np.ndarray | pd.Series,
    approved_mask: np.ndarray | pd.Series,
    *,
    mirr: np.ndarray | pd.Series | None = None,
    target_default: np.ndarray | pd.Series | None = None,
) -> PortfolioMetrics:
    """Evaluate a binary approval policy on the all-loan portfolio (rejected -> Treasury, excess 0).

    Zero approvals give an all-zero portfolio whose std is 0, so ``sharpe_ratio`` is NaN (undefined).
    """
    ex = np.asarray(excess_returns, dtype="float64")
    mask = np.asarray(approved_mask, dtype=bool)
    port = portfolio_excess_returns(ex, mask)

    n_total = len(ex)
    n_approved = int(np.sum(mask))
    approval_rate = float(n_approved / n_total) if n_total > 0 else float("nan")
    mean_ex, std_ex, sharpe = compute_sharpe_ratio(port)

    def _approved_mean(values: np.ndarray | pd.Series | None) -> float | None:
        if values is None:
            return None
        sub = np.asarray(values, dtype="float64")[mask]
        return float(np.nanmean(sub)) if len(sub) else float("nan")

    return PortfolioMetrics(
        n_total=n_total,
        n_approved=n_approved,
        approval_rate=approval_rate,
        mean_excess_return=mean_ex,
        std_excess_return=std_ex,
        sharpe_ratio=sharpe,
        approved_mean_excess_return=_approved_mean(ex),
        approved_mean_mirr=_approved_mean(mirr),
        approved_default_rate=_approved_mean(target_default),
    )


def _ci_from_draws(
    point_est: float, boot_vals: np.ndarray, *, n_bootstrap: int, alpha: float, method: str, n_clusters: int | None
) -> BootstrapCI:
    finite = boot_vals[~np.isnan(boot_vals)]
    if np.isnan(point_est) or len(finite) == 0:
        lo = hi = se = float("nan")
    else:
        lo, hi = (float(v) for v in np.quantile(finite, [alpha / 2.0, 1.0 - alpha / 2.0]))
        se = float(np.std(finite, ddof=1)) if len(finite) > 1 else float("nan")
    return BootstrapCI(
        estimate=point_est, ci_low=lo, ci_high=hi, se=se, n_bootstrap=n_bootstrap,
        alpha=alpha, method=method, n_clusters=n_clusters,
    )


def _check_bootstrap_args(n_bootstrap: int, alpha: float) -> None:
    if n_bootstrap < 10:
        raise ValueError("n_bootstrap must be >= 10.")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1).")


def _block_boot_sharpe(x: np.ndarray, inv: np.ndarray, draws: np.ndarray) -> np.ndarray:
    """Bootstrap Sharpe per draw from exact per-month sufficient statistics (== resampling whole months)."""
    n_clusters = draws.shape[1]
    shift = float(np.mean(x))
    xc = x - shift  # centered for numerical stability
    counts = np.bincount(inv, minlength=n_clusters).astype("float64")
    s1 = np.bincount(inv, weights=xc, minlength=n_clusters)
    s2 = np.bincount(inv, weights=xc * xc, minlength=n_clusters)
    n_b, s1_b, s2_b = draws @ counts, draws @ s1, draws @ s2
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_c = s1_b / n_b
        std_b = np.sqrt(np.maximum((s2_b - n_b * np.square(mean_c)) / (n_b - 1.0), 0.0))
        return np.where((n_b >= 2.0) & (std_b > 1e-15), (mean_c + shift) / std_b, np.nan)


def _month_draws(ym: np.ndarray, n_bootstrap: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(inverse month index, (n_bootstrap, n_months) multinomial month multiplicities)``."""
    unique_months, inv = np.unique(ym, return_inverse=True)
    m = len(unique_months)
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(m, np.full(m, 1.0 / m), size=n_bootstrap).astype("float64") if m else np.zeros((n_bootstrap, 0))
    return inv, draws


def block_bootstrap_sharpe_ci(
    excess_returns: np.ndarray | pd.Series,
    issue_ym: np.ndarray | pd.Series,
    approved_mask: np.ndarray | pd.Series | None = None,
    *,
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> BootstrapCI:
    """Issue-month block bootstrap CI for the all-loan portfolio Sharpe (whole months resampled)."""
    _check_bootstrap_args(n_bootstrap, alpha)
    port = portfolio_excess_returns(excess_returns, approved_mask)
    ym = np.asarray(issue_ym, dtype=object)
    if len(port) != len(ym):
        raise ValueError("excess_returns and issue_ym must have the same length.")
    valid = ~np.isnan(port)
    port, ym = port[valid], ym[valid]
    _, _, point_est = compute_sharpe_ratio(port)
    inv, draws = _month_draws(ym, n_bootstrap, seed)
    boot_vals = _block_boot_sharpe(port, inv, draws) if len(port) >= 2 else np.full(n_bootstrap, np.nan)
    return _ci_from_draws(
        point_est, boot_vals, n_bootstrap=n_bootstrap, alpha=alpha, method="issue_month_block", n_clusters=draws.shape[1]
    )


@dataclass(frozen=True)
class ApprovalRateSelection:
    """Sharpe-optimal approval rate q (the parameter transferred to a refit model) and its fold cutoffs."""

    approval_rate: float
    sharpe_ratio: float
    at_low_edge: bool
    fold_cutoffs: dict[str, float]
    curve: pd.DataFrame


def select_sharpe_optimal_approval_rate(
    val_pd: np.ndarray | pd.Series,
    val_excess_returns: np.ndarray | pd.Series,
    val_fold: np.ndarray | pd.Series,
    train_pd_by_fold: Mapping[str, np.ndarray | pd.Series],
    *,
    q_grid: Sequence[float] | np.ndarray | None = None,
) -> ApprovalRateSelection:
    """Pick the approval rate q maximizing pooled all-loan Sharpe over CV validation folds.

    For each fold f, ``cutoff_f(q)`` = q-quantile of fold f's model PD over fold f's Train; fold f
    Validation loans with ``PD <= cutoff_f`` are approved (rejected -> excess 0), then all folds are
    pooled. q only translates between fold models' PD scales; realized per-fold approval rates can
    differ from q (real risk shifts) and are reported in ``curve``. Default grid: q = 0.01 .. 1.00.
    ``at_low_edge`` is True when the optimum is the lowest q on the grid.
    """
    pd_arr = np.asarray(val_pd, dtype="float64")
    ex = np.asarray(val_excess_returns, dtype="float64")
    fold_arr = np.asarray(val_fold, dtype=object)
    if not (len(pd_arr) == len(ex) == len(fold_arr)):
        raise ValueError("val_pd, val_excess_returns and val_fold must have the same length.")
    if np.isnan(pd_arr).any():
        raise ValueError("val_pd contains NaN values.")
    folds = list(dict.fromkeys(fold_arr.tolist()))
    missing = [f for f in folds if f not in train_pd_by_fold]
    if missing:
        raise ValueError(f"Missing Train PD arrays for folds: {missing}")
    train_pd = {f: np.asarray(train_pd_by_fold[f], dtype="float64") for f in folds}
    fold_masks = {f: fold_arr == f for f in folds}
    grid = np.linspace(0.01, 1.0, 100) if q_grid is None else np.asarray(q_grid, dtype="float64")
    if ((grid <= 0.0) | (grid > 1.0)).any():
        raise ValueError("q_grid values must lie in (0, 1].")

    rows, cutoffs_by_q = [], {}
    for q in grid:
        cutoffs = {f: float(np.quantile(train_pd[f], q)) for f in folds}
        approve = np.zeros(len(pd_arr), dtype=bool)
        for f in folds:
            approve[fold_masks[f]] = pd_arr[fold_masks[f]] <= cutoffs[f]
        row = {
            "q": float(q),
            "sharpe_ratio": compute_sharpe_ratio(portfolio_excess_returns(ex, approve))[2],
            "pooled_approval_rate": float(approve.mean()) if len(approve) else float("nan"),
        }
        row.update({f"approval_rate_{f}": float(approve[fold_masks[f]].mean()) for f in folds})
        rows.append(row)
        cutoffs_by_q[float(q)] = cutoffs
    curve = pd.DataFrame(rows)

    finite = curve.loc[curve["sharpe_ratio"].notna()]
    if finite.empty:
        raise ValueError("No approval-rate candidate has a finite Sharpe.")
    best = finite.loc[finite["sharpe_ratio"].idxmax()]
    return ApprovalRateSelection(
        approval_rate=float(best["q"]),
        sharpe_ratio=float(best["sharpe_ratio"]),
        at_low_edge=bool(best["q"] <= finite["q"].min()),
        fold_cutoffs=cutoffs_by_q[float(best["q"])],
        curve=curve,
    )
