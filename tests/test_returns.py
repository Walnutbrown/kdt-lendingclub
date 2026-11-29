"""Unit tests for MIRR, excess return, Sharpe ratio, and bootstrap CI engine."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.returns import (
    block_bootstrap_sharpe_ci,
    compute_loan_mirr,
    compute_sharpe_ratio,
    evaluate_portfolio_policy,
    portfolio_excess_returns,
    select_sharpe_optimal_approval_rate,
)


def _amortizing_installment(principal: float, annual_rate: float, months: int) -> float:
    r_m = (1.0 + annual_rate) ** (1.0 / 12.0) - 1.0
    if abs(r_m) < 1e-15:
        return principal / months
    return principal * (r_m * (1.0 + r_m) ** months) / ((1.0 + r_m) ** months - 1.0)


def _amortizing_total_payment(principal: float, annual_rate: float, months: int) -> float:
    return _amortizing_installment(principal, annual_rate, months) * months


def _mirr_by_loop(principal: float, cashflows: dict[int, float], rf: float, horizon: int) -> float:
    """Reference MIRR: compound each month-t cashflow to the horizon at the monthly Treasury rate."""
    r = (1.0 + rf) ** (1.0 / 12.0) - 1.0
    fv = sum(c * (1.0 + r) ** (horizon - t) for t, c in cashflows.items())
    return (fv / principal) ** (12.0 / horizon) - 1.0


def test_mirr_equals_rf_when_loan_priced_at_risk_free_rate() -> None:
    rf_3y = 0.015
    rf_5y = 0.024
    df = pd.DataFrame(
        [
            {
                "funded_amnt": 10000.0,
                "installment": _amortizing_installment(10000.0, rf_3y, 36),
                "total_pymnt": _amortizing_total_payment(10000.0, rf_3y, 36),
                "recoveries": 0.0,
                "collection_recovery_fee": 0.0,
                "issue_d": pd.Timestamp("2013-01-01"),
                "last_pymnt_d": pd.Timestamp("2016-01-01"),
                "term_m": 36,
                "rf_rate": rf_3y,
            },
            {
                "funded_amnt": 20000.0,
                "installment": _amortizing_installment(20000.0, rf_5y, 60),
                "total_pymnt": _amortizing_total_payment(20000.0, rf_5y, 60),
                "recoveries": 0.0,
                "collection_recovery_fee": 0.0,
                "issue_d": pd.Timestamp("2013-01-01"),
                "last_pymnt_d": pd.Timestamp("2018-01-01"),
                "term_m": 60,
                "rf_rate": rf_5y,
            },
            # Zero risk-free rate edge case (0/0 limit)
            {
                "funded_amnt": 10000.0,
                "installment": 10000.0 / 36,
                "total_pymnt": 10000.0,
                "recoveries": 0.0,
                "collection_recovery_fee": 0.0,
                "issue_d": pd.Timestamp("2013-01-01"),
                "last_pymnt_d": pd.Timestamp("2016-01-01"),
                "term_m": 36,
                "rf_rate": 0.0,
            },
        ]
    )

    out = compute_loan_mirr(df)
    assert str(out["mirr"].dtype) == "float64"
    assert str(out["excess_return"].dtype) == "float64"
    np.testing.assert_allclose(out["mirr"].to_numpy(), [rf_3y, rf_5y, 0.0], atol=1e-12)
    np.testing.assert_allclose(out["excess_return"].to_numpy(), [0.0, 0.0, 0.0], atol=1e-12)
    # Non-annualized total return FV/P - 1 = (1 + MIRR)^(H/12) - 1
    np.testing.assert_allclose(
        out["total_return"].to_numpy(), [(1 + rf_3y) ** 3 - 1, (1 + rf_5y) ** 5 - 1, 0.0], atol=1e-12
    )


def test_mirr_edge_cases_prepay_default_zero_elapsed_and_extended() -> None:
    df = pd.DataFrame(
        [
            # 0: Total loss (0 payment, missing last_pymnt_d)
            {
                "funded_amnt": 10000.0,
                "installment": 300.0,
                "total_pymnt": 0.0,
                "recoveries": 0.0,
                "collection_recovery_fee": 0.0,
                "issue_d": pd.Timestamp("2013-06-01"),
                "last_pymnt_d": pd.NaT,
                "term_m": 36,
                "rf_rate": 0.01,
            },
            # 1: Missing last_pymnt_d but positive post-chargeoff recovery
            {
                "funded_amnt": 10000.0,
                "installment": 300.0,
                "total_pymnt": 2000.0,
                "recoveries": 2000.0,
                "collection_recovery_fee": 200.0,
                "issue_d": pd.Timestamp("2013-06-01"),
                "last_pymnt_d": pd.NaT,
                "term_m": 36,
                "rf_rate": 0.01,
            },
            # 2: Same-month payoff (elapsed == 0)
            {
                "funded_amnt": 10000.0,
                "installment": 300.0,
                "total_pymnt": 10100.0,
                "recoveries": 0.0,
                "collection_recovery_fee": 0.0,
                "issue_d": pd.Timestamp("2013-06-01"),
                "last_pymnt_d": pd.Timestamp("2013-06-01"),
                "term_m": 36,
                "rf_rate": 0.01,
            },
            # 3: Early prepayment at month 12
            {
                "funded_amnt": 10000.0,
                "installment": 300.0,
                "total_pymnt": 10800.0,
                "recoveries": 0.0,
                "collection_recovery_fee": 0.0,
                "issue_d": pd.Timestamp("2013-06-01"),
                "last_pymnt_d": pd.Timestamp("2014-06-01"),
                "term_m": 36,
                "rf_rate": 0.01,
            },
            # 4: Extended past contractual term (38 months on 36m)
            {
                "funded_amnt": 10000.0,
                "installment": 300.0,
                "total_pymnt": 12000.0,
                "recoveries": 0.0,
                "collection_recovery_fee": 0.0,
                "issue_d": pd.Timestamp("2013-06-01"),
                "last_pymnt_d": pd.Timestamp("2016-08-01"),
                "term_m": 36,
                "rf_rate": 0.01,
            },
        ]
    )

    out = compute_loan_mirr(df)
    assert np.isfinite(out["mirr"]).all()
    assert np.isfinite(out["excess_return"]).all()

    # Total loss == -1.0
    assert out.loc[0, "mirr"] == -1.0
    assert out.loc[0, "edge_case_flag"] == "zero_net_inflow"
    assert out.loc[0, "total_return"] == -1.0

    # Recovery only: net_recovery == 1800, no double counting of recoveries
    assert np.isclose(out.loc[1, "regular_pymnt"], 0.0)
    assert np.isclose(out.loc[1, "net_recovery"], 1800.0)
    assert -1.0 < out.loc[1, "mirr"] < 0.0
    assert out.loc[1, "edge_case_flag"] == "missing_last_pymnt_d"

    # Same-month payoff: positive modest excess return, no explosion
    assert 0.0 < out.loc[2, "excess_return"] < 0.02
    assert out.loc[2, "edge_case_flag"] == "zero_or_neg_elapsed"

    # Early prepayment: reinvested over 36m horizon, positive excess return
    assert 0.01 < out.loc[3, "excess_return"] < 0.05
    assert out.loc[3, "horizon_months"] == 36.0

    # Extended past term: horizon expanded to 38 months
    assert out.loc[4, "horizon_months"] == 38.0
    assert out.loc[4, "edge_case_flag"] == "extended_past_term"


def _loan(**kw: object) -> dict[str, object]:
    base = {
        "funded_amnt": 10000.0,
        "installment": 332.14,
        "recoveries": 0.0,
        "collection_recovery_fee": 0.0,
        "issue_d": pd.Timestamp("2013-01-01"),
        "term_m": 36,
        "rf_rate": 0.02,
    }
    base.update(kw)
    return base


def test_mirr_amortizing_schedule_hand_computed() -> None:
    inst = 332.14
    rows = [
        # 0: on schedule, full term: 36 installments (35 + final remainder == installment)
        _loan(total_pymnt=36 * inst, last_pymnt_d=pd.Timestamp("2016-01-01")),
        # 1: early prepayment lump at k=10 after 9 installments
        _loan(total_pymnt=9 * inst + 7000.0, last_pymnt_d=pd.Timestamp("2013-11-01")),
        # 2: charged off after 8 payments; net recovery 1350 at k + 5 = 13
        _loan(
            total_pymnt=8 * inst + 1500.0, recoveries=1500.0, collection_recovery_fee=150.0,
            last_pymnt_d=pd.Timestamp("2013-09-01"),
        ),
        # 3: late payer: k=20 but only 15.5 installments paid -> floor binds (n=15), remainder 0.5*inst at 20
        _loan(total_pymnt=15.5 * inst, last_pymnt_d=pd.Timestamp("2014-09-01")),
    ]
    out = compute_loan_mirr(pd.DataFrame(rows))
    expected = [
        _mirr_by_loop(10000.0, {t: inst for t in range(1, 37)}, 0.02, 36),
        _mirr_by_loop(10000.0, {**{t: inst for t in range(1, 10)}, 10: 7000.0}, 0.02, 36),
        _mirr_by_loop(10000.0, {**{t: inst for t in range(1, 9)}, 13: 1350.0}, 0.02, 36),
        _mirr_by_loop(10000.0, {**{t: inst for t in range(1, 16)}, 20: 0.5 * inst}, 0.02, 36),
    ]
    np.testing.assert_allclose(out["mirr"].to_numpy(), expected, rtol=0, atol=1e-12)
    assert out.loc[2, "net_recovery"] == pytest.approx(1350.0)


def test_mirr_cashflow_sum_identity_at_zero_rate() -> None:
    # With rf = 0, FV equals the plain sum of cashflows, so total_return reveals sum == reg + net_recovery
    rows = [
        _loan(total_pymnt=9 * 332.14 + 7000.0, last_pymnt_d=pd.Timestamp("2013-11-01"), rf_rate=0.0),
        _loan(total_pymnt=15.5 * 332.14, last_pymnt_d=pd.Timestamp("2014-09-01"), rf_rate=0.0),
        _loan(
            total_pymnt=5000.0, recoveries=1000.0, collection_recovery_fee=100.0,
            last_pymnt_d=pd.Timestamp("2014-01-01"), rf_rate=0.0,
        ),
    ]
    out = compute_loan_mirr(pd.DataFrame(rows))
    total_in = out["regular_pymnt"] + out["net_recovery"]
    np.testing.assert_allclose((out["total_return"] + 1.0) * 10000.0, total_in, rtol=0, atol=1e-9)
    np.testing.assert_allclose(out["regular_pymnt"], [9 * 332.14 + 7000.0, 15.5 * 332.14, 4000.0], atol=1e-9)


def test_mirr_requires_positive_installment() -> None:
    df = pd.DataFrame([_loan(total_pymnt=1000.0, last_pymnt_d=pd.Timestamp("2013-06-01"), installment=0.0)])
    with pytest.raises(ValueError, match="installment"):
        compute_loan_mirr(df)


def test_portfolio_policy_all_loan_definition() -> None:
    ex = np.array([0.05, 0.04, 0.03, -0.20, -0.30], dtype="float64")
    mirr = ex + 0.01
    default = np.array([0, 0, 0, 1, 1], dtype="int64")
    approve = np.array([True, True, True, False, False])

    # Rejected loans -> Treasury (excess 0); Sharpe over ALL loans
    port = portfolio_excess_returns(ex, approve)
    np.testing.assert_array_equal(port, [0.05, 0.04, 0.03, 0.0, 0.0])

    m_ok = evaluate_portfolio_policy(ex, approve, mirr=mirr, target_default=default)
    assert np.isclose(m_ok.approval_rate, 0.60)
    assert np.isclose(m_ok.mean_excess_return, 0.024)  # = approval_rate * approved mean
    assert np.isclose(m_ok.std_excess_return, np.std(port, ddof=1))
    assert np.isclose(m_ok.sharpe_ratio, 0.024 / np.std(port, ddof=1))
    assert np.isclose(m_ok.approved_mean_excess_return, 0.04)
    assert np.isclose(m_ok.approved_mean_mirr, 0.05)
    assert np.isclose(m_ok.approved_default_rate, 0.0)

    # Full approval == plain Sharpe of all excess returns
    m_all = evaluate_portfolio_policy(ex, np.ones(5, dtype=bool))
    assert np.isclose(m_all.sharpe_ratio, compute_sharpe_ratio(ex)[2])

    # Zero approvals -> all-zero portfolio, std 0 -> Sharpe NaN (documented rule)
    m_none = evaluate_portfolio_policy(ex, np.zeros(5, dtype=bool))
    assert m_none.n_approved == 0 and np.isnan(m_none.sharpe_ratio)


def test_sharpe_shrinks_to_zero_as_approval_rate_goes_to_zero() -> None:
    rng = np.random.default_rng(1)
    ex = rng.normal(0.03, 0.10, size=20_000)
    order = np.argsort(-ex)  # approve best loans first (worst case for Sharpe inflation)
    sharpes = []
    for k in (10_000, 1_000, 100, 10):
        mask = np.zeros(len(ex), dtype=bool)
        mask[order[:k]] = True
        sharpes.append(evaluate_portfolio_policy(ex, mask).sharpe_ratio)
    assert sharpes[-1] < sharpes[-2] < sharpes[-3]
    assert sharpes[-1] < 0.05


def test_block_bootstrap_ci_uses_all_loan_portfolio() -> None:
    rng = np.random.default_rng(123)
    months = np.repeat(["2014-01", "2014-02", "2014-03", "2014-04", "2014-05", "2014-06"], 50)
    ex = rng.normal(loc=0.03, scale=0.08, size=len(months))

    block_ci = block_bootstrap_sharpe_ci(ex, months, n_bootstrap=400, seed=42)
    assert block_ci.method == "issue_month_block"
    assert block_ci.n_clusters == 6
    assert block_ci.ci_low < block_ci.estimate < block_ci.ci_high
    assert np.isclose(block_ci.estimate, compute_sharpe_ratio(ex)[2])
    assert block_ci == block_bootstrap_sharpe_ci(ex, months, n_bootstrap=400, seed=42)  # deterministic

    # A mask is equivalent to passing the zero-filled all-loan portfolio array
    mask = ex > 0.0
    assert block_bootstrap_sharpe_ci(ex, months, mask, n_bootstrap=200, seed=3) == block_bootstrap_sharpe_ci(
        np.where(mask, ex, 0.0), months, n_bootstrap=200, seed=3
    )


def test_fold_cutoff_uses_that_folds_train_pd_only() -> None:
    rng = np.random.default_rng(0)
    train_pd = {"F1": rng.uniform(0.0, 1.0, 4000), "F2": rng.uniform(0.0, 0.5, 4000)}  # different PD scales
    val_pd = np.concatenate([rng.uniform(0.0, 1.0, 2000), rng.uniform(0.0, 0.5, 2000)])
    val_fold = np.array(["F1"] * 2000 + ["F2"] * 2000, dtype=object)
    excess = rng.normal(0.02, 0.05, 4000)

    sel = select_sharpe_optimal_approval_rate(val_pd, excess, val_fold, train_pd, q_grid=[0.3, 0.6])
    q = sel.approval_rate
    assert sel.fold_cutoffs == {f: pytest.approx(float(np.quantile(train_pd[f], q))) for f in train_pd}

    # Changing F2's Train PD moves only F2's cutoff
    sel2 = select_sharpe_optimal_approval_rate(
        val_pd, excess, val_fold, {**train_pd, "F2": train_pd["F2"] * 2.0}, q_grid=[q]
    )
    assert sel2.fold_cutoffs["F1"] == pytest.approx(sel.fold_cutoffs["F1"])
    assert sel2.fold_cutoffs["F2"] == pytest.approx(2.0 * sel.fold_cutoffs["F2"])

    # Same scale in Train and Validation -> realized approval ~ q in each fold
    row = sel.curve.loc[sel.curve["q"] == q].iloc[0]
    assert abs(row["approval_rate_F1"] - q) < 0.05 and abs(row["approval_rate_F2"] - q) < 0.05


def test_riskier_validation_fold_gets_lower_realized_approval() -> None:
    rng = np.random.default_rng(1)
    train_pd = {"F1": rng.uniform(0.0, 1.0, 4000), "F2": rng.uniform(0.0, 1.0, 4000)}
    # F2 validation loans are riskier than its Train distribution (PD shifted up)
    val_pd = np.concatenate([rng.uniform(0.0, 1.0, 2000), np.clip(rng.uniform(0.0, 1.0, 2000) + 0.2, 0, 1)])
    val_fold = np.array(["F1"] * 2000 + ["F2"] * 2000, dtype=object)
    excess = rng.normal(0.02, 0.05, 4000)
    curve = select_sharpe_optimal_approval_rate(val_pd, excess, val_fold, train_pd, q_grid=[0.5]).curve
    assert curve.loc[0, "approval_rate_F2"] < curve.loc[0, "approval_rate_F1"] - 0.1
    assert curve.loc[0, "pooled_approval_rate"] == pytest.approx(
        (curve.loc[0, "approval_rate_F1"] + curve.loc[0, "approval_rate_F2"]) / 2
    )


def test_select_sharpe_optimal_approval_rate_argmax_and_low_edge() -> None:
    rng = np.random.default_rng(5)
    n = 6000
    train_pd = {"F1": rng.uniform(0.0, 1.0, 5000)}
    val_pd = rng.uniform(0.0, 1.0, n)
    val_fold = np.array(["F1"] * n, dtype=object)
    noise = rng.normal(0.0, 0.001, n)

    # Good loans up to PD 0.3: interior optimum near q = 0.3 (all-loan Sharpe rises with q until bad loans enter)
    excess = np.where(val_pd <= 0.3, 0.05 + noise, -0.5)
    sel = select_sharpe_optimal_approval_rate(val_pd, excess, val_fold, train_pd)
    finite = sel.curve.loc[sel.curve["sharpe_ratio"].notna()]
    assert sel.sharpe_ratio == pytest.approx(finite["sharpe_ratio"].max())
    assert abs(sel.approval_rate - 0.3) <= 0.02 and sel.at_low_edge is False

    # Only PD <= 0.05 loans are good and the grid starts at 0.05 -> optimum at the low edge
    excess = np.where(val_pd <= 0.05, 0.05 + noise, -0.5)
    sel = select_sharpe_optimal_approval_rate(val_pd, excess, val_fold, train_pd, q_grid=[0.05, 0.5, 1.0])
    assert sel.approval_rate == 0.05 and sel.at_low_edge is True


def test_select_sharpe_optimal_approval_rate_input_errors() -> None:
    with pytest.raises(ValueError, match="Missing Train PD"):
        select_sharpe_optimal_approval_rate([0.1], [0.01], ["F9"], {"F1": [0.1]})
    with pytest.raises(ValueError, match="No approval-rate candidate"):
        # single loan -> Sharpe undefined everywhere
        select_sharpe_optimal_approval_rate([0.1], [0.01], ["F1"], {"F1": [0.1, 0.2]})
