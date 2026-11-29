"""Schema governance, leakage prevention, and data audit utilities for LendingClub."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


# (b) Pure post-origination leakage variables: NEVER model input, drop in Stage-1 cleaning.
POST_ORIGINATION_LEAKAGE_DROP_COLS: dict[str, str] = {
    "pymnt_plan": "사후 채무조정 상환계획 진입 여부",
    "out_prncp": "사후 잔여 미상환 원금 (Current/종결 여부 직결)",
    "out_prncp_inv": "사후 투자자 기준 잔여 원금",
    "next_pymnt_d": "사후 다음 상환 예정일 (Current 여부 직결)",
    "last_credit_pull_d": "사후 신용조회일",
    "last_fico_range_high": "사후 FICO 점수 상한 (치명적 신용점수 누수)",
    "last_fico_range_low": "사후 FICO 점수 하한 (치명적 신용점수 누수)",
    "hardship_flag": "사후 채무조정(Hardship) 진입 플래그",
    "hardship_type": "사후 채무조정 유형",
    "hardship_reason": "사후 채무조정 사유",
    "hardship_status": "사후 채무조정 상태",
    "deferral_term": "사후 채무조정 유예 기간",
    "hardship_amount": "사후 채무조정 이자액",
    "hardship_start_date": "사후 채무조정 시작일",
    "hardship_end_date": "사후 채무조정 종료일",
    "payment_plan_start_date": "사후 채무조정 상환계획 시작일",
    "hardship_length": "사후 채무조정 기간",
    "hardship_dpd": "사후 채무조정 시점 연체일수",
    "hardship_loan_status": "사후 채무조정 시점 대출 상태",
    "orig_projected_additional_accrued_interest": "사후 채무조정 예상 추가 발생 이자",
    "hardship_payoff_balance_amount": "사후 채무조정 시점 상환 잔액",
    "hardship_last_payment_amount": "사후 채무조정 시점 직전 상환액",
    "debt_settlement_flag": "사후 채무감면 합의 여부",
}

# (c) Evaluation / return / Treasury matching / target / split-key ONLY variables.
# NEVER fed as model inputs (most are post-origination cashflow/target variables).
EVALUATION_ONLY_COLS: dict[str, str] = {
    "id": "대출 고유 식별자 (중복 제거·조인 키; 모델 입력 제외)",
    "issue_d": "발행월 (시간순 분할 키 + 미국 국채 3년/5년 수익률 매칭 키)",
    "loan_status": "타깃 변수 (부도/완납 라벨 생성 및 코호트 성숙도 판정 전용)",
    "funded_amnt": "실제 펀딩 원금 (MIRR 초기 현금유출 CF0 계산용; loan_amnt와 사실상 중복)",
    "funded_amnt_inv": "투자자 펀딩 원금 (투자자 관점 현금흐름 보조 검증용)",
    "total_pymnt": "사후 누적 총 상환 수취액 (MIRR 현금유입 계산 핵심 변수; 모델 입력 금지)",
    "total_pymnt_inv": "사후 투자자 귀속 누적 상환액 (투자자 관점 MIRR 검증용; 모델 입력 금지)",
    "total_rec_prncp": "사후 누적 회수 원금 (현금흐름 분해 검증용; 모델 입력 금지)",
    "total_rec_int": "사후 누적 회수 이자 (현금흐름 분해 검증용; 모델 입력 금지)",
    "total_rec_late_fee": "사후 누적 연체료 수취액 (현금흐름 분해 검증용; 모델 입력 금지)",
    "recoveries": "사후 부도 추심 회수금 (LGD/MIRR 회수 현금흐름 계산용; 모델 입력 금지)",
    "collection_recovery_fee": "사후 추심 수수료 (순회수금 계산용; 모델 입력 금지)",
    "last_pymnt_d": "사후 마지막 상환월 (조기상환/부도시점 현금흐름 타이밍 계산용; 모델 입력 금지)",
    "last_pymnt_amnt": "사후 마지막 상환 금액 (최종 시점 현금흐름 검증용; 모델 입력 금지)",
}

# Origination-time variables that are ALSO referenced during MIRR / Treasury evaluation.
ORIGINATION_ALSO_USED_IN_EVAL: set[str] = {
    "loan_amnt",
    "term",
    "int_rate",
    "installment",
}

# Origination-time variables that carry no predictive signal or raw identifier/free-text noise.
ORIGINATION_STAGE1_DROP_CANDIDATES: dict[str, str] = {
    "url": "LendingClub 내부 URL (id 포함 단순 링크, 예측력 없음)",
    "policy_code": "단일 상수(1.0) 여부 확인 후 분산 0이면 제거",
    "emp_title": "초고카디널리티 자유 텍스트 (Stage-1 경량화 시 제거 또는 별도 NLP 피처 검토)",
    "title": "고카디널리티 자유 텍스트 (purpose와 중복, Stage-1 경량화 시 제거)",
}

MATURE_RESOLVED_STATUSES: set[str] = {"Fully Paid", "Charged Off"}
NON_POLICY_STATUS_PREFIX = "Does not meet the credit policy."

# Canonical Plan A chronological split (60/20/20-closest monthly boundaries, 36m & 60m both >=98% mature)
PLAN_A_SPLIT_BOUNDS: list[tuple[str, str, str]] = [
    ("Train", "2012-08", "2014-08"),
    ("Validation", "2014-09", "2014-12"),
    ("Test", "2015-01", "2015-04"),
]

# 4-Fold Expanding Window Time-Series CV strictly inside Development (2012-08 ~ 2014-12).
# Fold 4 matches the primary OOT Train/Validation holdout boundary; Test (2015-01 ~ 2015-04) remains locked.
PLAN_A_EXPANDING_CV_FOLDS: list[dict[str, str]] = [
    {
        "fold": "Fold 1",
        "train_start": "2012-08",
        "train_end": "2013-11",
        "val_start": "2013-12",
        "val_end": "2014-02",
    },
    {
        "fold": "Fold 2",
        "train_start": "2012-08",
        "train_end": "2014-02",
        "val_start": "2014-03",
        "val_end": "2014-05",
    },
    {
        "fold": "Fold 3",
        "train_start": "2012-08",
        "train_end": "2014-05",
        "val_start": "2014-06",
        "val_end": "2014-08",
    },
    {
        "fold": "Fold 4 (Primary Holdout)",
        "train_start": "2012-08",
        "train_end": "2014-08",
        "val_start": "2014-09",
        "val_end": "2014-12",
    },
]


def classify_all_columns(columns: Iterable[str]) -> pd.DataFrame:
    """Classify every dataset column into (a) origination input, (b) leakage drop, (c) eval-only."""
    rows: list[dict[str, object]] = []
    for col in columns:
        if col in POST_ORIGINATION_LEAKAGE_DROP_COLS:
            group = "(b) 사후 누수 차단 변수"
            stage1_action = "DROP (누수 차단)"
            rationale = POST_ORIGINATION_LEAKAGE_DROP_COLS[col]
            also_eval = False
        elif col in EVALUATION_ONLY_COLS:
            group = "(c) 수익률/국채 비교 평가 전용 변수"
            stage1_action = "KEEP_EVAL_ONLY (모델 입력 금지)"
            rationale = EVALUATION_ONLY_COLS[col]
            also_eval = True
        else:
            group = "(a) 심사 시점 허용 입력 변수"
            if col in ORIGINATION_STAGE1_DROP_CANDIDATES:
                stage1_action = "DROP_CANDIDATE (비예측/고카디널리티)"
                rationale = ORIGINATION_STAGE1_DROP_CANDIDATES[col]
            else:
                stage1_action = "KEEP_FEATURE"
                rationale = "대출 심사·승인 시점에 확정되는 차주·신용·계약 정보"
            also_eval = col in ORIGINATION_ALSO_USED_IN_EVAL

        rows.append(
            {
                "column": col,
                "category": group,
                "stage1_action": stage1_action,
                "also_used_in_eval": also_eval,
                "rationale": rationale,
            }
        )
    return pd.DataFrame(rows)


def parse_issue_d(series: pd.Series) -> pd.Series:
    """Parse LendingClub issue_d strings like 'Dec-2018' to month-start Timestamps."""
    return pd.to_datetime(series, format="%b-%Y", errors="coerce")


def parse_term_months(series: pd.Series) -> pd.Series:
    """Parse ' 36 months' / ' 60 months' into nullable Int64 months."""
    extracted = series.astype("string").str.extract(r"(\d+)", expand=False)
    return pd.to_numeric(extracted, errors="coerce").astype("Int64")


def parse_percent_col(series: pd.Series) -> pd.Series:
    """Parse percentage strings like '13.56%' into numeric float64."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    cleaned = series.astype("string").str.strip().str.rstrip("%")
    return pd.to_numeric(cleaned, errors="coerce")


def identify_banner_rows(df: pd.DataFrame) -> pd.Series:
    """Identify non-data banner/footer rows (e.g., 'Loans that do not meet...', 'Total amount funded...')."""
    id_str = df["id"].astype("string").str.strip()
    non_numeric_id = ~id_str.str.fullmatch(r"\d+", na=False)
    missing_core = df["loan_amnt"].isna() & df["issue_d"].isna() & df["loan_status"].isna()
    return non_numeric_id & missing_core


def identify_non_policy_rows(df: pd.DataFrame) -> pd.Series:
    """Identify loans whose loan_status starts with 'Does not meet the credit policy.'."""
    return df["loan_status"].astype("string").str.startswith(NON_POLICY_STATUS_PREFIX, na=False)


def compute_cohort_maturity(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate loan_status proportions by issue_month and term_months."""
    work = pd.DataFrame(
        {
            "issue_dt": parse_issue_d(df["issue_d"]),
            "term_m": parse_term_months(df["term"]),
            "loan_status": df["loan_status"].astype("string"),
        }
    ).dropna(subset=["issue_dt", "term_m"])

    work["issue_ym"] = work["issue_dt"].dt.to_period("M").astype(str)
    work["is_fp"] = work["loan_status"] == "Fully Paid"
    work["is_co"] = work["loan_status"] == "Charged Off"
    work["is_current"] = work["loan_status"] == "Current"
    work["is_resolved"] = work["is_fp"] | work["is_co"]
    work["is_other_active"] = ~(work["is_resolved"] | work["is_current"])

    agg = (
        work.groupby(["issue_ym", "term_m"], as_index=False)
        .agg(
            n_loans=("loan_status", "size"),
            n_fp=("is_fp", "sum"),
            n_co=("is_co", "sum"),
            n_current=("is_current", "sum"),
            n_other_active=("is_other_active", "sum"),
            n_resolved=("is_resolved", "sum"),
        )
        .sort_values(["term_m", "issue_ym"])
        .reset_index(drop=True)
    )
    agg["pct_fp"] = agg["n_fp"] / agg["n_loans"]
    agg["pct_co"] = agg["n_co"] / agg["n_loans"]
    agg["pct_current"] = agg["n_current"] / agg["n_loans"]
    agg["pct_other_active"] = agg["n_other_active"] / agg["n_loans"]
    agg["resolved_rate"] = agg["n_resolved"] / agg["n_loans"]
    agg["resolved_default_rate"] = np.where(
        agg["n_resolved"] > 0, agg["n_co"] / agg["n_resolved"], np.nan
    )
    return agg
