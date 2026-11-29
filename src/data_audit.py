"""Schema governance, leakage prevention, and data audit utilities for LendingClub."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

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

# (1) Origination-time variables dropped before modeling by domain, governance,
# temporal-proxy, or Data-Dictionary definitional equivalence rules (9 columns).
ORIGINATION_STAGE1_DROP_CANDIDATES: dict[str, str] = {
    "url": "LendingClub 내부 URL (id 포함 단순 링크, 예측력 없음)",
    "policy_code": "단일 상수(1.0) 분산 0으로 제거",
    "emp_title": "초고카디널리티 자유 텍스트 제거",
    "title": "고카디널리티 자유 텍스트 (purpose와 중복) 제거",
    "zip_code": "고카디널리티 우편번호 (예측력 미약 및 지역 차별 규제 이슈로 제거)",
    "addr_state": "주(State) 지역 변수 (예측력 미약 및 공정대출 지역 차별 이슈로 제거)",
    "initial_list_status": "기관 통매각(w) 채널 배정 변수 (연도별 비중 급변 시간 추세 대리변수로 제거)",
    "num_sats": "정상 계좌 수 (신규 심사 시점 정의상 open_acc와 동일 의미 중복으로 제거)",
    "num_rev_tl_bal_gt_0": "잔액>0 리볼빙 계좌 수 (정의상 num_actv_rev_tl과 동일 의미 중복으로 제거)",
}

# (2) Origination-time variables structurally unintroduced (>95% missing) or constant (nunique<=1)
# across Fold 1 Train (and Plan A Train; verified with assert in 01 notebook; 30 columns: 14 post-2015-12
# bureau fields + 16 post-2015-10 joint/co-applicant fields). Dropped in Stage-2 Parquet creation.
ORIGINATION_UNINTRODUCED_COLS: dict[str, str] = {
    "open_acc_6m": "2015-12 도입 신용국 변수 (Plan A 학습 구간 100% 결측으로 제거)",
    "open_act_il": "2015-12 도입 신용국 변수 (Plan A 학습 구간 100% 결측으로 제거)",
    "open_il_12m": "2015-12 도입 신용국 변수 (Plan A 학습 구간 100% 결측으로 제거)",
    "open_il_24m": "2015-12 도입 신용국 변수 (Plan A 학습 구간 100% 결측으로 제거)",
    "mths_since_rcnt_il": "2015-12 도입 신용국 변수 (Plan A 학습 구간 100% 결측으로 제거)",
    "total_bal_il": "2015-12 도입 신용국 변수 (Plan A 학습 구간 100% 결측으로 제거)",
    "il_util": "2015-12 도입 신용국 변수 (Plan A 학습 구간 100% 결측으로 제거)",
    "open_rv_12m": "2015-12 도입 신용국 변수 (Plan A 학습 구간 100% 결측으로 제거)",
    "open_rv_24m": "2015-12 도입 신용국 변수 (Plan A 학습 구간 100% 결측으로 제거)",
    "max_bal_bc": "2015-12 도입 신용국 변수 (Plan A 학습 구간 100% 결측으로 제거)",
    "all_util": "2015-12 도입 신용국 변수 (Plan A 학습 구간 100% 결측으로 제거)",
    "inq_fi": "2015-12 도입 신용국 변수 (Plan A 학습 구간 100% 결측으로 제거)",
    "total_cu_tl": "2015-12 도입 신용국 변수 (Plan A 학습 구간 100% 결측으로 제거)",
    "inq_last_12m": "2015-12 도입 신용국 변수 (Plan A 학습 구간 100% 결측으로 제거)",
    "application_type": "2015-10 공동신청 도입 전 단일 상수('Individual', 분산 0)로 제거",
    "annual_inc_joint": "2015-10 공동신청 도입 변수 (Plan A 학습 구간 100% 결측으로 제거)",
    "dti_joint": "2015-10 공동신청 도입 변수 (Plan A 학습 구간 100% 결측으로 제거)",
    "verification_status_joint": "2015-10 공동신청 도입 변수 (Plan A 학습 구간 100% 결측으로 제거)",
    "revol_bal_joint": "2015-10 공동신청 도입 변수 (Plan A 학습 구간 100% 결측으로 제거)",
    "sec_app_fico_range_low": "공동신청자 신용국 변수 (Plan A 학습 구간 100% 결측으로 제거)",
    "sec_app_fico_range_high": "공동신청자 신용국 변수 (Plan A 학습 구간 100% 결측으로 제거)",
    "sec_app_earliest_cr_line": "공동신청자 신용개설일 문자열 (Plan A 학습 구간 100% 결측으로 제거)",
    "sec_app_inq_last_6mths": "공동신청자 신용국 변수 (Plan A 학습 구간 100% 결측으로 제거)",
    "sec_app_mort_acc": "공동신청자 신용국 변수 (Plan A 학습 구간 100% 결측으로 제거)",
    "sec_app_open_acc": "공동신청자 신용국 변수 (Plan A 학습 구간 100% 결측으로 제거)",
    "sec_app_revol_util": "공동신청자 신용국 변수 (Plan A 학습 구간 100% 결측으로 제거)",
    "sec_app_open_act_il": "공동신청자 신용국 변수 (Plan A 학습 구간 100% 결측으로 제거)",
    "sec_app_num_rev_accts": "공동신청자 신용국 변수 (Plan A 학습 구간 100% 결측으로 제거)",
    "sec_app_chargeoff_within_12_mths": "공동신청자 신용국 변수 (Plan A 학습 구간 100% 결측으로 제거)",
    "sec_app_collections_12_mths_ex_med": "공동신청자 신용국 변수 (Plan A 학습 구간 100% 결측으로 제거)",
}

# (3) Origination-time variables parsed/merged into lossless derived columns in Stage-2 Parquet (4 -> 3).
ORIGINATION_STATELESS_MERGE_COLS: dict[str, str] = {
    "term": "무상태 정수 파싱 term_m (36 / 60, Int64) 변환 후 문자열 원본 제거",
    "fico_range_low": "무상태 평균 fico_avg = (fico_range_low + fico_range_high) / 2 파생 후 원본 제거",
    "fico_range_high": "무상태 평균 fico_avg = (fico_range_low + fico_range_high) / 2 파생 후 원본 제거",
    "earliest_cr_line": "발행월 대비 신용이력 개월 수 credit_history_months 파생 후 원본 제거",
}

# LendingClub endogenous pricing / rating outputs.
# Under the Pure Borrower Scorecard mode (default), these are held in Parquet ONLY for
# MIRR cashflow calculation, diagnostics, and the lc_subgrade benchmark — excluded from model X.
LC_PRICING_COLS: dict[str, str] = {
    "grade": "LendingClub 부여 신용등급 (모델 입력 제외; 수익률 진단 전용 보존)",
    "sub_grade": "LendingClub 부여 세부등급 (독자 모형 입력 제외; lc_subgrade 벤치마크 전용 보존)",
    "int_rate": "LendingClub 부여 약정 이자율 (독자 모형 입력 제외; 수익률 진단 전용 보존)",
    "installment": "월 원리금 균등상환액 (int_rate 결정론적 함수라 독자 모형 입력 제외; MIRR 현금흐름 전용 보존)",
}

# "Default" (121+ days past due, pre-charge-off) is a final default outcome (2026-11-29 team decision, P2-1).
DEFAULT_STATUSES: frozenset[str] = frozenset({"Charged Off", "Default"})
MATURE_RESOLVED_STATUSES: set[str] = {"Fully Paid", *DEFAULT_STATUSES}
NON_POLICY_STATUS_PREFIX = "Does not meet the credit policy."

# Start = first month where no model-usable bureau feature is structurally absent (>=50% missing);
# verified in 01 notebook via find_feature_availability_start(). End = 60m >=98% maturity cutoff.
PLAN_A_START_YM = "2012-09"

# Canonical Plan A chronological split (60/20/20-closest monthly boundaries, 36m & 60m both >=98% mature)
PLAN_A_SPLIT_BOUNDS: list[tuple[str, str, str]] = [
    ("Train", PLAN_A_START_YM, "2014-08"),
    ("Validation", "2014-09", "2014-12"),
    ("Test", "2015-01", "2015-04"),
]

# 4-Fold Expanding Window Time-Series CV strictly inside Development (PLAN_A_START_YM ~ 2014-12).
# Fold 4 matches the primary Train/Validation holdout boundary; Test (2015-01 ~ 2015-04) remains locked.
PLAN_A_EXPANDING_CV_FOLDS: list[dict[str, str]] = [
    {
        "fold": "Fold 1",
        "train_start": PLAN_A_START_YM,
        "train_end": "2013-11",
        "val_start": "2013-12",
        "val_end": "2014-02",
    },
    {
        "fold": "Fold 2",
        "train_start": PLAN_A_START_YM,
        "train_end": "2014-02",
        "val_start": "2014-03",
        "val_end": "2014-05",
    },
    {
        "fold": "Fold 3",
        "train_start": PLAN_A_START_YM,
        "train_end": "2014-05",
        "val_start": "2014-06",
        "val_end": "2014-08",
    },
    {
        "fold": "Fold 4 (Primary Holdout)",
        "train_start": PLAN_A_START_YM,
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
                stage1_action = "DROP_CANDIDATE (비예측/고카디널리티/시간대리/정의중복)"
                rationale = ORIGINATION_STAGE1_DROP_CANDIDATES[col]
            elif col in ORIGINATION_UNINTRODUCED_COLS:
                stage1_action = "DROP_UNINTRODUCED (학습구간 미도입·단일상수)"
                rationale = ORIGINATION_UNINTRODUCED_COLS[col]
            elif col in ORIGINATION_STATELESS_MERGE_COLS:
                stage1_action = "MERGE_AND_DROP (파생 통합 후 원본 제거)"
                rationale = ORIGINATION_STATELESS_MERGE_COLS[col]
            elif col in LC_PRICING_COLS:
                stage1_action = "HOLD_OUT_LC_PRICING (독자 모형 입력 제외·평가/벤치마크 보존)"
                rationale = LC_PRICING_COLS[col]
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


def find_feature_availability_start(
    monthly_missing: pd.DataFrame,
    reference_months: int = 12,
    usable_max_missing: float = 0.05,
    structural_threshold: float = 0.5,
) -> tuple[str, list[str]]:
    """Return (start_ym, usable_cols) from a month x feature missing-rate table (index 'YYYY-MM').

    usable_cols: features whose mean missing rate over the last `reference_months` rows is below
    `usable_max_missing` (i.e. features the model will actually use). start_ym: first month from which
    no usable feature is structurally absent (missing >= `structural_threshold`) through the last month.
    Pass a table that ends at the Train end so Validation/Test X never influences the choice.
    """
    mm = monthly_missing.sort_index()
    usable = mm.columns[mm.tail(reference_months).mean() < usable_max_missing].tolist()
    if not usable:
        raise ValueError("No usable features in the reference window.")
    absent = mm[usable].max(axis=1) >= structural_threshold
    if absent.iloc[-1]:
        raise ValueError("Usable features are structurally absent in the last month.")
    last_absent_pos = int(np.flatnonzero(absent.to_numpy())[-1]) if absent.any() else -1
    return str(mm.index[last_absent_pos + 1]), usable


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
    work["is_co"] = work["loan_status"].isin(DEFAULT_STATUSES)  # n_co / pct_co count Charged Off + Default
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


def find_last_mature_ym(
    mat_df: pd.DataFrame, term_val: int, threshold: float = 0.98, *, start_ym: str = "2012-01"
) -> str:
    """Last issue month (from ``start_ym``) before the first month whose ``resolved_rate < threshold``.

    ``mat_df`` is ``compute_cohort_maturity`` output. If no month falls below, returns the last month.
    """
    sub = mat_df[(mat_df["term_m"] == term_val) & (mat_df["issue_ym"] >= start_ym)].sort_values("issue_ym")
    if sub.empty:
        raise ValueError(f"No cohorts for term {term_val} from {start_ym}.")
    below = sub[sub["resolved_rate"] < threshold]
    if below.empty:
        return str(sub["issue_ym"].max())
    before = sub[sub["issue_ym"] < below["issue_ym"].iloc[0]]
    if before.empty:
        raise ValueError(f"First month {below['issue_ym'].iloc[0]} is already below threshold {threshold}.")
    return str(before["issue_ym"].max())


def compute_feature_woe_iv(
    series: pd.Series,
    target: pd.Series,
    *,
    is_numeric: bool | None = None,
    n_bins: int = 10,
    min_cat_pct: float = 0.01,
    smoothing: float = 0.5,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Compute in-sample WOE and IV for a single feature against binary target (1=bad, 0=good).

    - Numeric features: quantile bins (up to `n_bins`, duplicate edges merged) + dedicated 'MISSING' bin.
    - Categorical features: per-level bins with levels < `min_cat_pct` share grouped into 'RARE' + 'MISSING' bin.
    - WOE = ln(%good / %bad) with `smoothing` (default 0.5) applied to any zero-count cell.
    """
    y = pd.Series(target).reset_index(drop=True)
    s = pd.Series(series).reset_index(drop=True)
    if len(s) != len(y):
        raise ValueError(f"Feature length ({len(s)}) != target length ({len(y)}).")
    if len(s) == 0:
        raise ValueError("Cannot compute WOE/IV on empty input.")

    numeric_flag = pd.api.types.is_numeric_dtype(s) if is_numeric is None else is_numeric
    missing_mask = s.isna()

    if numeric_flag:
        non_null = pd.to_numeric(s[~missing_mask], errors="coerce")
        # Treat any coerced NaNs as missing as well
        if non_null.isna().any():
            missing_mask = missing_mask | s.isna()
            non_null = non_null.dropna()
        bins = pd.Series(index=s.index, dtype="object")
        ordered_non_missing_labels: list[str] = []
        if len(non_null) > 0:
            if non_null.nunique() == 1:
                only_val = str(non_null.iloc[0])
                bins.loc[non_null.index] = only_val
                ordered_non_missing_labels = [only_val]
            else:
                q_binned = pd.qcut(non_null, q=n_bins, duplicates="drop")
                ordered_non_missing_labels = [str(cat) for cat in q_binned.cat.categories]
                bins.loc[non_null.index] = q_binned.astype(str)
        if missing_mask.any():
            bins.loc[missing_mask] = "MISSING"
        bin_order = ordered_non_missing_labels + (["MISSING"] if missing_mask.any() else [])
        dtype_group = "numeric"
    else:
        s_str = s.astype("string")
        total_n = len(s_str)
        non_null_str = s_str[~missing_mask]
        vc = non_null_str.value_counts(dropna=True)
        rare_levels = set(vc[vc / total_n < min_cat_pct].index.tolist())
        bins = s_str.where(~missing_mask, other="MISSING").astype("object")
        if rare_levels:
            bins = bins.where(~bins.isin(rare_levels), other="RARE")
        # Order non-missing levels by count desc, then RARE, then MISSING
        counts = bins.value_counts()
        regular = [lvl for lvl in counts.index if lvl not in {"RARE", "MISSING"}]
        bin_order = regular + (["RARE"] if "RARE" in counts.index else []) + (
            ["MISSING"] if "MISSING" in counts.index else []
        )
        dtype_group = "categorical"

    work = pd.DataFrame({"bin": bins, "y": y.astype(int)})
    grouped = (
        work.groupby("bin", observed=False)["y"]
        .agg(n_total="size", n_bad="sum")
        .reindex(bin_order)
        .reset_index()
    )
    grouped["n_good"] = grouped["n_total"] - grouped["n_bad"]
    grouped["share_pct"] = grouped["n_total"] / len(work) * 100.0
    grouped["default_rate_pct"] = grouped["n_bad"] / grouped["n_total"] * 100.0

    g_adj = np.where(grouped["n_good"] == 0, smoothing, grouped["n_good"].astype("float64"))
    b_adj = np.where(grouped["n_bad"] == 0, smoothing, grouped["n_bad"].astype("float64"))
    pct_good = g_adj / g_adj.sum()
    pct_bad = b_adj / b_adj.sum()
    grouped["woe"] = np.log(pct_good / pct_bad)
    grouped["iv_contrib"] = (pct_good - pct_bad) * grouped["woe"]

    total_iv = float(grouped["iv_contrib"].sum())

    if "MISSING" in set(grouped["bin"]):
        miss_row = grouped.loc[grouped["bin"] == "MISSING"].iloc[0]
        missing_share_pct = float(miss_row["share_pct"])
        missing_default_rate_pct = float(miss_row["default_rate_pct"])
    else:
        missing_share_pct = 0.0
        missing_default_rate_pct = float("nan")

    if numeric_flag:
        non_miss_bins = grouped[grouped["bin"] != "MISSING"]
        if len(non_miss_bins) >= 2 and non_miss_bins["woe"].nunique() > 1:
            rank_s = pd.Series(np.arange(len(non_miss_bins), dtype="float64"))
            woe_s = non_miss_bins["woe"].reset_index(drop=True)
            rho = float(rank_s.corr(woe_s, method="spearman"))
            if pd.isna(rho):
                woe_trend = "0"
            elif rho >= 0.3:
                woe_trend = "+"
            elif rho <= -0.3:
                woe_trend = "-"
            else:
                woe_trend = "non-mono"
        else:
            woe_trend = "0"
    else:
        woe_trend = "N/A"

    bin_table = grouped[
        ["bin", "n_total", "share_pct", "n_good", "n_bad", "default_rate_pct", "woe", "iv_contrib"]
    ].copy()
    summary = {
        "dtype_group": dtype_group,
        "n_bins": int(len(bin_table)),
        "iv": total_iv,
        "missing_share_pct": missing_share_pct,
        "missing_default_rate_pct": missing_default_rate_pct,
        "woe_trend": woe_trend,
    }
    return bin_table, summary


def compute_woe_iv_table(
    df: pd.DataFrame,
    features: Sequence[str],
    target_col: str = "y_default",
    *,
    numeric_cols: set[str] | None = None,
    n_bins: int = 10,
    min_cat_pct: float = 0.01,
    smoothing: float = 0.5,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Compute WOE/IV summary table (sorted by IV descending) and per-feature bin tables."""
    target = df[target_col]
    rows: list[dict[str, object]] = []
    bin_tables: dict[str, pd.DataFrame] = {}

    for col in features:
        is_num = (col in numeric_cols) if numeric_cols is not None else None
        bin_tbl, summary = compute_feature_woe_iv(
            df[col],
            target,
            is_numeric=is_num,
            n_bins=n_bins,
            min_cat_pct=min_cat_pct,
            smoothing=smoothing,
        )
        bin_tables[col] = bin_tbl
        rows.append({"feature": col, **summary})

    summary_df = (
        pd.DataFrame(rows)
        .sort_values("iv", ascending=False)
        .reset_index(drop=True)
    )
    return summary_df, bin_tables
