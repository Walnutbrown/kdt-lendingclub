"""Unit tests for LendingClub schema classification and audit helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_audit import (
    EVALUATION_ONLY_COLS,
    LC_PRICING_COLS,
    ORIGINATION_STAGE1_DROP_CANDIDATES,
    ORIGINATION_STATELESS_MERGE_COLS,
    ORIGINATION_UNINTRODUCED_COLS,
    PLAN_A_EXPANDING_CV_FOLDS,
    PLAN_A_SPLIT_BOUNDS,
    PLAN_A_START_YM,
    POST_ORIGINATION_LEAKAGE_DROP_COLS,
    classify_all_columns,
    compute_cohort_maturity,
    compute_feature_woe_iv,
    compute_woe_iv_table,
    find_feature_availability_start,
    find_last_mature_ym,
    identify_banner_rows,
    identify_non_policy_rows,
    parse_issue_d,
    parse_percent_col,
    parse_term_months,
)


def test_leakage_and_eval_sets_are_disjoint() -> None:
    buckets = [
        set(POST_ORIGINATION_LEAKAGE_DROP_COLS),
        set(EVALUATION_ONLY_COLS),
        set(ORIGINATION_STAGE1_DROP_CANDIDATES),
        set(ORIGINATION_UNINTRODUCED_COLS),
        set(ORIGINATION_STATELESS_MERGE_COLS),
        set(LC_PRICING_COLS),
    ]
    for i in range(len(buckets)):
        for j in range(i + 1, len(buckets)):
            overlap = buckets[i] & buckets[j]
            assert not overlap, f"Overlapping governance sets ({i}, {j}): {overlap}"


def test_classify_all_columns_partitions_cleanly() -> None:
    cols = [
        "id",
        "issue_d",
        "loan_status",
        "loan_amnt",
        "int_rate",
        "fico_range_low",
        "initial_list_status",
        "num_sats",
        "total_pymnt",
        "last_fico_range_low",
        "hardship_flag",
        "url",
    ]
    tbl = classify_all_columns(cols)
    assert len(tbl) == len(cols)
    by_col = tbl.set_index("column")
    assert by_col.loc["loan_amnt", "category"] == "(a) 심사 시점 허용 입력 변수"
    assert by_col.loc["loan_amnt", "stage1_action"] == "KEEP_FEATURE"
    assert by_col.loc["loan_amnt", "also_used_in_eval"] == True  # noqa: E712
    assert by_col.loc["int_rate", "category"] == "(a) 심사 시점 허용 입력 변수"
    assert by_col.loc["int_rate", "stage1_action"].startswith("HOLD_OUT_LC_PRICING")
    assert by_col.loc["fico_range_low", "stage1_action"].startswith("MERGE_AND_DROP")
    assert by_col.loc["initial_list_status", "stage1_action"].startswith("DROP_CANDIDATE")
    assert by_col.loc["num_sats", "stage1_action"].startswith("DROP_CANDIDATE")
    assert by_col.loc["last_fico_range_low", "category"] == "(b) 사후 누수 차단 변수"
    assert by_col.loc["total_pymnt", "category"] == "(c) 수익률/국채 비교 평가 전용 변수"
    assert by_col.loc["url", "stage1_action"].startswith("DROP_CANDIDATE")


def test_banner_and_non_policy_detection() -> None:
    df = pd.DataFrame(
        {
            "id": ["1001", "1002", "Loans that do not meet the credit policy", "Total amount funded in policy code 1: 100"],
            "loan_amnt": [10000.0, 12000.0, None, None],
            "issue_d": ["Jan-2016", "Jan-2016", None, None],
            "loan_status": [
                "Fully Paid",
                "Does not meet the credit policy. Status:Fully Paid",
                None,
                None,
            ],
        }
    )
    banners = identify_banner_rows(df)
    assert banners.tolist() == [False, False, True, True]
    non_policy = identify_non_policy_rows(df)
    assert non_policy.tolist() == [False, True, False, False]


def test_parsers_and_cohort_maturity() -> None:
    df = pd.DataFrame(
        {
            "issue_d": ["Jan-2016", "Jan-2016", "Jan-2016", "Jan-2016"],
            "term": [" 36 months", " 36 months", " 36 months", " 60 months"],
            "int_rate": ["10.50%", "15.00%", "12.00%", "18.25%"],
            "loan_status": ["Fully Paid", "Charged Off", "Current", "Current"],
        }
    )
    assert parse_issue_d(df["issue_d"]).dt.year.tolist() == [2016, 2016, 2016, 2016]
    assert parse_term_months(df["term"]).tolist() == [36, 36, 36, 60]
    assert parse_percent_col(df["int_rate"]).round(2).tolist() == [10.5, 15.0, 12.0, 18.25]

    mat = compute_cohort_maturity(df)
    row_36 = mat[mat["term_m"] == 36].iloc[0]
    assert row_36["n_loans"] == 3
    assert abs(row_36["resolved_rate"] - (2 / 3)) < 1e-6
    assert abs(row_36["resolved_default_rate"] - 0.5) < 1e-6


def test_cohort_maturity_counts_default_status_as_resolved_default() -> None:
    df = pd.DataFrame(
        {
            "issue_d": ["Jan-2015"] * 4,
            "term": [" 36 months"] * 4,
            "loan_status": ["Fully Paid", "Charged Off", "Default", "Late (31-120 days)"],
        }
    )
    row = compute_cohort_maturity(df).iloc[0]
    assert row["n_resolved"] == 3 and row["n_co"] == 2
    assert abs(row["resolved_default_rate"] - 2 / 3) < 1e-9


def test_find_last_mature_ym() -> None:
    mat = pd.DataFrame(
        {
            "term_m": [36] * 5 + [60] * 2,
            "issue_ym": ["2011-12", "2012-01", "2012-02", "2012-03", "2012-04", "2012-01", "2012-02"],
            # 2011-12 is below threshold but before start_ym, 2012-04 recovers after first immature month
            "resolved_rate": [0.50, 1.00, 0.99, 0.97, 0.99, 1.0, 1.0],
        }
    )
    assert find_last_mature_ym(mat, 36, 0.98) == "2012-02"
    assert find_last_mature_ym(mat, 36, 0.95) == "2012-04"
    assert find_last_mature_ym(mat, 60, 0.98) == "2012-02"
    with pytest.raises(ValueError):
        find_last_mature_ym(mat, 36, 0.98, start_ym="2012-03")


def test_plan_a_split_and_expanding_cv_strictly_chronological() -> None:
    # Split bounds must be strictly non-overlapping and ordered
    (_, tr_s, tr_e), (_, va_s, va_e), (_, te_s, te_e) = PLAN_A_SPLIT_BOUNDS
    assert tr_s <= tr_e < va_s <= va_e < te_s <= te_e
    assert tr_s == PLAN_A_START_YM

    # Expanding CV folds must stay strictly inside Dev (<= va_e) and never touch Test
    prev_val_end = ""
    for fold in PLAN_A_EXPANDING_CV_FOLDS:
        assert fold["train_start"] == tr_s
        assert fold["train_start"] <= fold["train_end"] < fold["val_start"] <= fold["val_end"]
        assert fold["val_end"] < te_s
        if prev_val_end:
            assert fold["val_start"] > prev_val_end
        prev_val_end = fold["val_end"]
    assert PLAN_A_EXPANDING_CV_FOLDS[-1]["train_end"] == tr_e
    assert PLAN_A_EXPANDING_CV_FOLDS[-1]["val_end"] == va_e


def test_find_feature_availability_start() -> None:
    months = [f"2012-{m:02d}" for m in range(1, 13)] + [f"2013-{m:02d}" for m in range(1, 13)]
    mm = pd.DataFrame(index=months)
    # Introduced in 2012-04, but still 80% missing in 2012-08 -> start must be 2012-09
    mm["late_feature"] = [1.0] * 3 + [0.9, 0.9, 0.9, 0.9, 0.8] + [0.02] * 16
    mm["always_ok"] = 0.01
    # Naturally sparse (~60% missing) -> not a usable feature, must not drive the start month
    mm["sparse"] = 0.6
    start, usable = find_feature_availability_start(mm)
    assert start == "2012-09"
    assert set(usable) == {"late_feature", "always_ok"}


def test_woe_iv_missing_bin_and_rare_grouping() -> None:
    rng = np.random.default_rng(42)
    n = 400
    y = pd.Series(rng.integers(0, 2, size=n))
    # Numeric with 10% missing
    x_num = pd.Series(rng.normal(size=n))
    x_num.iloc[:40] = np.nan
    num_tbl, num_sum = compute_feature_woe_iv(x_num, y, is_numeric=True, n_bins=10)
    assert "MISSING" in set(num_tbl["bin"])
    assert abs(num_sum["missing_share_pct"] - 10.0) < 1e-6
    assert np.isfinite(num_sum["missing_default_rate_pct"])

    # Categorical with missing and a <1% rare level (2 / 400 = 0.5%)
    x_cat = pd.Series(["A"] * 200 + ["B"] * 158 + ["RARE_LVL"] * 2 + [None] * 40)
    cat_tbl, cat_sum = compute_feature_woe_iv(x_cat, y, is_numeric=False, min_cat_pct=0.01)
    assert "MISSING" in set(cat_tbl["bin"])
    assert "RARE" in set(cat_tbl["bin"])
    assert "RARE_LVL" not in set(cat_tbl["bin"])
    assert abs(cat_sum["missing_share_pct"] - 10.0) < 1e-6
    assert cat_sum["woe_trend"] == "N/A"


def test_woe_iv_smoothing_finite_and_signal_separation() -> None:
    # 1) Perfectly separated feature (zero-count cells require 0.5 smoothing -> finite & large IV)
    n = 200
    y = pd.Series([0] * 100 + [1] * 100)
    x_sep_num = pd.Series(np.concatenate([np.linspace(0, 1, 100), np.linspace(10, 11, 100)]))
    sep_tbl, sep_sum = compute_feature_woe_iv(x_sep_num, y, is_numeric=True, n_bins=5)
    assert np.all(np.isfinite(sep_tbl["woe"]))
    assert np.isfinite(sep_sum["iv"])
    assert sep_sum["iv"] > 2.0
    assert sep_sum["woe_trend"] == "-"  # higher x -> higher bad rate -> lower WOE

    x_sep_cat = pd.Series(["GOOD_ONLY"] * 100 + ["BAD_ONLY"] * 100)
    sep_cat_tbl, sep_cat_sum = compute_feature_woe_iv(x_sep_cat, y, is_numeric=False)
    assert np.all(np.isfinite(sep_cat_tbl["woe"]))
    assert np.isfinite(sep_cat_sum["iv"])
    assert sep_cat_sum["iv"] > 2.0

    # 2) Pure noise / zero-signal feature -> IV close to 0
    x_noise = pd.Series([0, 1, 2, 3] * 50)
    y_balanced = pd.Series([0, 0, 0, 0, 1, 1, 1, 1] * 25)
    _, noise_sum = compute_feature_woe_iv(x_noise, y_balanced, is_numeric=True, n_bins=4)
    assert noise_sum["iv"] < 1e-6

    # 3) Summary table sorts descending by IV
    df = pd.DataFrame({"sep": x_sep_num, "noise": x_noise, "y_default": y})
    summary_df, tables = compute_woe_iv_table(df, ["noise", "sep"], target_col="y_default")
    assert summary_df["feature"].tolist() == ["sep", "noise"]
    assert set(tables.keys()) == {"sep", "noise"}
