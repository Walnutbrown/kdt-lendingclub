"""Unit tests for LendingClub schema classification and audit helpers."""

from __future__ import annotations

import pandas as pd

from src.data_audit import (
    EVALUATION_ONLY_COLS,
    PLAN_A_EXPANDING_CV_FOLDS,
    PLAN_A_SPLIT_BOUNDS,
    POST_ORIGINATION_LEAKAGE_DROP_COLS,
    classify_all_columns,
    compute_cohort_maturity,
    identify_banner_rows,
    identify_non_policy_rows,
    parse_issue_d,
    parse_percent_col,
    parse_term_months,
)


def test_leakage_and_eval_sets_are_disjoint() -> None:
    overlap = set(POST_ORIGINATION_LEAKAGE_DROP_COLS) & set(EVALUATION_ONLY_COLS)
    assert not overlap, f"Overlapping columns between leakage and eval-only: {overlap}"


def test_classify_all_columns_partitions_cleanly() -> None:
    cols = [
        "id",
        "issue_d",
        "loan_status",
        "loan_amnt",
        "int_rate",
        "total_pymnt",
        "last_fico_range_low",
        "hardship_flag",
        "url",
    ]
    tbl = classify_all_columns(cols)
    assert len(tbl) == len(cols)
    by_col = tbl.set_index("column")
    assert by_col.loc["loan_amnt", "category"] == "(a) 심사 시점 허용 입력 변수"
    assert by_col.loc["loan_amnt", "also_used_in_eval"] == True  # noqa: E712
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


def test_plan_a_split_and_expanding_cv_strictly_chronological() -> None:
    # Split bounds must be strictly non-overlapping and ordered
    (_, tr_s, tr_e), (_, va_s, va_e), (_, te_s, te_e) = PLAN_A_SPLIT_BOUNDS
    assert tr_s <= tr_e < va_s <= va_e < te_s <= te_e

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
