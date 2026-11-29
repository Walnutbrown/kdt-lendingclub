# Stage 2 의사결정 기록서 (보고서 취합용)

- **작성 기준**: 2단계(1차 정제 `.parquet` 생성 파이프라인, MIRR·국채 초과수익률·샤프지수 평가 엔진) 완료 시점
- **목적**: 수익률 산식·현금흐름 가정, 엣지케이스 처리, 포트폴리오 정의와 신뢰구간 설계, 그리고 3단계 모델·승인율 선택 절차의 근거와 한계를 보고서 취합 형식으로 정리함.
- **관련 산출물**: `src/preprocessing.py`, `src/returns.py`, `tests/test_preprocessing.py`, `tests/test_returns.py`, `notebooks/02_clean_parquet_and_mirr_eval.ipynb`

---

## 의사결정 1. 1차 정제 `.parquet` 스키마 분리 및 무손실 정밀도 파이프라인

### 1. 고민한 지점

- 원본 CSV 2개(`2,925,493`행, 약 `2,026 MB`)를 매 실험마다 직접 파싱하면 Colab/로컬에서 시간이 오래 걸리고 RAM 부담이 크다.
- 반대로 1차 정제 단계에서 결측률이 높거나 상관관계가 낮은 변수를 미리 제거하면, 3단계 Expanding Window CV의 각 Fold `train` 내부에서 독립적으로 수행해야 할 통계적 변수 선택 원칙(Stage 1 의사결정 4)을 훼손하게 된다.
- 또한 `float64 → float32`, `int64 → int8/Int16` 다운캐스팅 없이도 Colab 무료 런타임(12GB RAM)에서 충분히 가벼운 용량을 달성할 수 있는지 검증이 필요했다.

### 2. 선택한 이유

- **단일 스트리밍 패스(`chunksize=250_000`) + 2종 `.parquet` 분리 생성**:
  - 주 실험용 `data/processed/lendingclub_plan_a.parquet` (`2012-09 ~ 2015-04`, 36m+60m 종결 대출 **514,665행 × 82열**, 디스크 **55.08 MB**; P2-1 `Default` 포함 전 514,649행)
  - 보조 장기 OOT 스트레스 테스트용 `data/processed/lendingclub_oot_36m.parquet` (`2015-05 ~ 2017-03`, 36m 종결 대출 **598,380행 × 82열**, 디스크 **63.79 MB**; P2-1 전 598,227행)
- **`01` 검진 결과 100% 직결 스키마 (원본 141열 → 정제 Parquet 82열 = 순수 차주 피처 60열 + 평가·벤치마크 전용 22열)**:
  - 사후 누수 23개(`POST_ORIGINATION_LEAKAGE_DROP_COLS`), 도메인·규제·시간대리·정의중복 9개(`ORIGINATION_STAGE1_DROP_CANDIDATES`: `url`, `policy_code`, `emp_title`, `title`, `zip_code`, `addr_state`, `initial_list_status`, `num_sats`, `num_rev_tl_bal_gt_0`), 그리고 `01`에서 Fold 1 Train 결측 >95% 또는 단일 상수로 확인된 미도입 컬럼 30개(`ORIGINATION_UNINTRODUCED_COLS`: 2015-12 도입 14개 + 2015-10 공동차주 16개)를 Parquet 생성 시점에 일괄 제거해 **남은 60개 피처 중 전량 결측·상수 컬럼이 0개**임을 보장한다.
  - 무상태 규칙 변환인 `term → term_m`(`Int64`), `fico_range_low/high → fico_avg`(`float64`), `earliest_cr_line → credit_history_months`(`float64`)를 Stage-2 Parquet 생성 시점에 적용하고 원본 4개 컬럼을 제거한다(스키마 버전 `LABEL_RULE_VERSION = v4`로 구버전 캐시 불일치 시 자동 재빌드).
  - **독자 신용평가모형 기준(`INCLUDE_LC_PRICING_FEATURES = False`)**: LendingClub이 자체 스코어카드로 부여한 `grade`, `sub_grade`, `int_rate`, `installment` 4개는 모델 입력(`get_feature_columns()`)에서 제외하되, MIRR 현금흐름 계산(`installment`), 수익률 진단(`grade`, `int_rate`), 공식 등급 벤치마크(`lc_subgrade`의 `sub_grade`)를 위해 평가·벤치마크 전용(`get_eval_columns()`, 총 22열)으로 보존한다(향후 가격 포함 모드로 전환 시 토글 상수 한 줄로 재빌드 없이 복원 가능).
  - **다중공선성 변수의 Parquet 보존**: `total_acc` 합산 항등식이나 `tot_cur_bal`–`tot_hi_cred_lim` 등 다중공선성 변수는 트리 모델(XGBoost·RandomForest)에서 무해하므로 Parquet에서는 제거하지 않고, 3단계 로지스틱 파이프라인 내부에서만 `VIF <= 10`으로 축소한다.
- **무손실 파싱 및 정밀도 보존**: `int_rate`/`revol_util`/`rf_rate`/`fico_avg`/`credit_history_months`는 `float64`, `term_m`은 `Int64`, `target_default`는 `int64`, 보존 날짜 2종(`issue_d`, `last_pymnt_d`; `earliest_cr_line`은 파싱 후 경과개월수로 치환)은 `datetime64`로 무손실 변환하며 `assert_no_downcast_numeric_dtypes()`로 다운캐스팅을 금지한다. 미국 국채수익률(`us_treasury_3y_5y_monthly.csv`)은 발행월·만기(3y/5y) 기준 연환산 소수(`rf_rate`, 예: `1.05% → 0.0105`)로 조인해 결측 0건을 검증했다.
- **Test 봉인 가드**: `load_plan_a_development()`가 Parquet 읽기 단계에서 Train·Validation만 읽고 `issue_ym <= "2014-12"`를 검사해, 2단계 및 3단계 튜닝 중 봉인된 Test(`2015-01 ~ 2015-04`) 조회를 코드 수준에서 차단했다.

### 3. 얻는 것과 한계

- **얻는 것**: 원본 대비 디스크 용량을 약 **97.3% 절감**(2,026 MB → Plan A 55.08 MB)하면서도 수치 정밀도 손실 0%, 개발 구간 전체 RAM **243.40 MB**(구버전 118열 대비 약 30% 추가 절감) 및 유효 피처 60개 전량 가용 상태로 Colab에서 수 초 내에 적재·반복 실험이 가능하다.
- **한계**: 공유 폴더에 기존 `v2` 스키마 Parquet이 올라가 있는 상태에서는 Colab 최초 실행 시 출처·버전 검증(`LABEL_RULE_VERSION = v4`)이 이를 거부하고 원본 CSV에서 자동 재빌드한다(약 1~2분 소요; 추후 공유 폴더 Parquet을 `v4`로 교체하면 즉시 재사용 가능). 또한 하위 기간 Fold에서의 우발적 희소성을 막기 위해 3단계 `Pipeline` 내부에도 `DropSparseColumns` 안전장치를 유지한다.

---

## 의사결정 2. 개별 대출 MIRR 현금흐름·재투자율 가정 및 엣지케이스 처리

### 1. 고민한 지점

- 일반 내부수익률(IRR)은 (1) 매월 회수되는 원리금을 대출의 고금리(10~25%)로 계속 재투자한다는 비현실적 가정을 내포하고, (2) 조기상환(예: 1개월 완납) 시 연환산 수익률이 비정상적으로 폭증하거나 무상환 부도(`total_pymnt=0`) 시 해가 존재하지 않는 문제가 있다.
- 또한 LendingClub 요약 데이터는 월별 상환 원장이 아니라 누적 합계(`total_pymnt`, `recoveries`, `collection_recovery_fee`, `last_pymnt_d`)만 제공하므로, `recoveries` 중복 합산 여부와 현금흐름 타이밍·평가 만기($H$)를 어떻게 정의할지 검증이 필요했다.

### 2. 선택한 이유

- **회계 항등식 실측 검증 (`recoveries` 중복 합산 차단)**:
  - 개발 구간 실측 결과 `total_pymnt ≡ total_rec_prncp + total_rec_int + total_rec_late_fee + recoveries`가 최대 오차 `$0.01` 이내로 성립함을 확인했다.
  - 따라서 정기 상환 현금유입은 $C_{\text{reg}} = \max(\text{total\_pymnt} - \text{recoveries}, 0)$, 추심 수수료를 차감한 순회수금은 $C_{\text{rec,net}} = \max(\text{recoveries} - \text{collection\_recovery\_fee}, 0)$으로 정확히 분해했다(순현금흐름 음수 0건).
- **매칭 미국 국채수익률(`rf_rate`) 재투자 + 계약 만기 기준 평가 지평($H = \max(\text{term\_m}, m_{\text{eff}})$)**:
  - **원리금균등 상환 스케줄 (2026-11-29 변경, 이전: 1..m_eff 균등 분할)**: $k$ = 발행월부터 `last_pymnt_d`까지 개월 수(기존 $m_{\text{eff}}$ 엣지 처리 유지). 1..$n$월에 `installment`를 받고 $n = \min(k-1, \lfloor C_{\text{reg}} / \text{installment} \rfloor)$, $k$월에 나머지 $C_{\text{reg}} - n \cdot \text{installment}$(조기상환 일시금 또는 마지막 납입)를 받는다. 현금흐름 합은 정확히 $C_{\text{reg}}$다. `installment`는 독자 신용평가모형 기준(`INCLUDE_LC_PRICING_FEATURES = False`)에서 모델 피처(`get_feature_columns()`)에서는 제외하고 평가 전용(`get_eval_columns()`)으로 Parquet에 보존해 MIRR 계산에 쓴다.
  - 부도 후 추심 순회수금은 $t_{\text{rec}} = \min(k + 5, H)$에 받는다(상각이 약 150일 연체 시점이므로 5개월, 이전 6개월).
  - 월간 재투자율 $r_{f,m} = (1 + r_f)^{1/12} - 1$(발행월 매칭 국채)로 모든 현금흐름을 계약 만기 시점 $H$까지 복리 재투자한 뒤(닫힌 형식 연금 FV) 연환산 MIRR을 계산한다:
    $$\text{MIRR} = \left(\frac{FV_{\text{reg}}(H) + FV_{\text{rec}}(H)}{\text{funded\_amnt}}\right)^{12 / H} - 1, \quad \text{Excess Return} = \text{MIRR} - r_f$$
  - 이 공식은 **무위험금리 $r_f$로 발행되어 정상 상환된 원리금균등 대출의 MIRR이 기계 정밀도 수준에서 정확히 $r_f$ (초과수익률 = 0.0)**가 되는 금융 수학적 항등식을 만족한다(단위 테스트 검증 완료).
  - 조기상환 대출은 남은 기간 동안 국채수익률 $r_f$로 재투자되므로, 동일 3년/5년 만기 미국 국채와 **동일한 투자 지평(Horizon)**에서 공정 비교되며 수익률 폭증이 발생하지 않는다.
- **엣지케이스 처리 근거 (개발 구간 395,231건 전수 점검 결과 결측·무한대 0건)**:
  - `zero_net_inflow` (55건, 0.014%, 100% 부도): $FV \le 0 \implies \text{MIRR} = -1.0$ (`-100%` 전액 손실).
  - `missing_last_pymnt_d` (206건, 0.052%, 100% 부도): 정기 상환 없이 부도 후 추심 회수만 발생한 케이스로, 추심 시점을 $t_{\text{rec}} = \min(5, H)$로 적용해 평균 MIRR `-48.13%`로 안정적으로 계산.
  - `zero_or_neg_elapsed` (36건, 0.009%, 0% 부도): 발행 당월 즉시 상환된 대출로 $m_{\text{eff}} = 1$로 보정해 0 나눗셈을 방지하고 남은 기간 국채 재투자 반영(평균 MIRR `+1.24%`).
  - `extended_past_term` (22,703건, 5.74%): 청구 주기/연체 후 완납 등으로 `last_pymnt_d`가 계약 만기보다 1개월 이상 뒤인 경우 $H = m_{\text{eff}}$로 확장해 음수 재투자 지수를 방지(평균 MIRR `+7.33%`).

### 3. 얻는 것과 한계

- **얻는 것**: IRR의 재투자율 왜곡·조기상환 폭증·무상환 발산 문제를 모두 해결했으며, 개발 구간(395,231건)에서 완납(`+5.97%`) vs 상각(`-12.60%`), 36m(만기 그룹 내 Sharpe `0.2310`) vs 60m(`0.1458`), 등급 내 Sharpe Grade A(`0.3649`) → G(`-0.0229`)까지 금융 직관에 완벽히 부합하는 분포를 확인했다.
- **한계**: 실제 월별 원장이 아니라 누적 합계와 `installment`로 만든 스케줄이다. 연체·부분 납입의 정확한 시점은 알 수 없어 `floor` 규칙으로 근사하고, 추심 시차 5개월도 가정이다. 균등 분할 대비 개발 구간 평균 MIRR은 `2.883% → 2.840%`로 약간 낮아졌다(조기상환 일시금이 뒤로 가서 재투자 이자가 줄어듦). 당시 국채금리(`0.34% ~ 1.77%`)가 낮아 순위에 미치는 영향은 작다.

---

## 의사결정 3. 발행월 Block Bootstrap 신뢰구간 (최소 승인율 조건 폐지)

### 1. 고민한 지점

- 개별 대출을 독립(IID)으로 보는 부트스트랩은 같은 발행월 대출이 거시경기·심사기준을 공유한다는 점을 무시해 CI를 지나치게 좁힌다(IID 함수 삭제 전 측정: pooled 13개월에서 IID 폭이 Block 폭의 약 1/5).
- 이전에는 체리피킹 방지를 위해 최소 승인율 20% 조건을 두었으나, 전체 대출 포트폴리오 정의(의사결정 6)에서는 승인율이 0으로 가면 Sharpe가 0으로 가므로 지표 자체가 체리피킹을 막는다.

### 2. 선택한 이유

- **최소 승인율 조건을 폐지했다 (2026-11-29 사용자 결정)**. 승인율 제약 없이 Sharpe 최대점을 고르고, 최적점이 grid의 가장 낮은 승인율이면 `at_low_edge` 경고로 표시한다.
- **CI는 발행월 Block Bootstrap만 쓴다** (`block_bootstrap_sharpe_ci`): 발행월 단위로 복원추출(월별 충분통계량 기반 정확 구현). Loan-IID bootstrap 함수는 제거했다.

### 3. 얻는 것과 한계

- **얻는 것**: 임의의 승인율 하한 없이 지표 정의만으로 소수 승인 왜곡을 막고, 월별 거시 변동을 반영한 CI를 쓴다.
- **한계**: 단일 Validation Fold는 3~4개월, Test는 4개월이라 클러스터가 적어 CI 해상도가 낮다. Test CI는 참고용이다.

---

## 의사결정 4. Stage 3 선택 절차: 전체 대출 포트폴리오 Sharpe 최대 (모델, 승인율 q)

### 1. 고민한 지점

- 팀 의도는 Sharpe가 가장 높은 모델과 승인 기준을 고르는 것이다. 여러 (모델, 승인율) 중 최댓값을 고르면 선택된 Sharpe가 낙관적으로 부풀려진다(선택 편향). 또 fold 모델에서 고른 기준을 재학습 모델에 옮기는 방법을 정해야 한다.
- 등급 컷오프 벤치마크와 paired ΔSharpe 비교는 선택 기준이 아니어서 제거했다 (2026-11-29 사용자 결정).

### 2. 선택한 이유

**Stage 3 절차**

1. **승인 규칙**: `PD <= t`이면 승인합니다. 36m과 60m에 같은 `t` 하나를 씁니다.
2. **하이퍼파라미터**: 같은 4-fold Expanding CV 안에서 fold 평균 AUC / logloss로 고릅니다. 전처리와 모델은 각 fold의 Train에서만 fit합니다. OOF PD는 고른 하이퍼파라미터로 학습한 fold별 모델의 Validation 예측입니다.
3. **선택**: (모델, 승인율 `q`)를 CV Validation OOF에서 전체 대출 포트폴리오 Sharpe(미승인 = 국채, 초과수익률 0) 최대로 고릅니다(`select_sharpe_optimal_approval_rate`, 승인율 하한 없음).
   - fold별 모델의 PD 척도가 다르므로 PD 값 하나를 pooled OOF에 그대로 쓰지 않습니다. 각 fold `f`에서 `cutoff_f(q)` = fold `f` 모델 PD의 fold `f` Train 분포 `q` 분위수로 바꾸고, fold `f` Validation 대출 중 `PD <= cutoff_f`를 승인합니다. 4개 Validation fold(`2013-12 ~ 2014-12`)의 승인·미승인을 합쳐 Sharpe를 계산하고 `q` grid에서 최대점을 고릅니다.
   - fold별 실제 승인율은 `q`와 다를 수 있습니다. Validation이 Train보다 위험하면 승인율이 낮아집니다. 이 값을 함께 보고합니다.
   - 함께 보고할 것: 승인율–Sharpe 곡선(`curve`의 `q` 대 `sharpe_ratio`, pooled·fold별 실제 승인율), `at_low_edge` 경고(최적점이 grid의 최저 `q`이면 grid를 넓혀 다시 봄), fold별 Sharpe와 발행월 block bootstrap 95% CI(`block_bootstrap_sharpe_ci`), Fold 1~3에서 고른 `q`를 Fold 4에 적용한 Sharpe(선택 낙관 편향 확인용).
4. **최종**: 전체 개발 구간(`2012-09 ~ 2014-12`)으로 다시 fit합니다. `q`를 PD 컷오프로 바꿉니다(컷오프 = 재학습 모델의 개발 구간 PD 분포의 `q` 분위수). 이 컷오프를 고정한 뒤 Test와 OOT-36m에 한 번만 적용하고, Test에서 실제로 나온 승인율을 함께 보고합니다. Test 4개월 block CI는 클러스터가 4개뿐이라 참고용입니다.

### 왜 PD 값이 아니라 승인율 분위수로 옮기는가

> 이 블록은 앞으로 만들 Stage 3 노트북에서 threshold 코드 바로 위에 둡니다.

1. **재학습하면 PD 척도가 바뀝니다.** 최종 모델은 전체 개발 구간으로 다시 학습하므로 학습 데이터 크기와 기본 부도율이 fold 모델과 다릅니다. fold 모델끼리도 마찬가지입니다. 그래서 PD 분포가 이동하고, 한 모델에서 고른 PD 값(예: 0.12)이 다른 모델에서는 같은 위험 수준을 뜻하지 않습니다.
2. **Sharpe가 실제로 고른 것은 순위입니다.** 선택 결과의 의미는 "학습 분포 기준으로 위험이 가장 낮은 상위 `q`%를 승인한다"입니다. 이것은 순위에 대한 결정이라 모델을 다시 학습해도 그대로 유지됩니다.
3. **부도율이 시간에 따라 움직입니다.** 개발 구간 안에서도 부도율이 Train 16.48%에서 Validation 18.25%로 오릅니다. PD 값은 기간 사이에 보정(calibration)이 맞지 않으므로, PD 값 자체를 옮기는 것은 근거가 약합니다.
4. **`q`는 모델 사이의 번역에만 씁니다.** `q`는 각 모델의 학습 PD 분포에서 PD 컷오프로 바뀌고, 평가 구간(fold Validation, Test, OOT-36m)에는 그 고정 PD 컷오프를 적용합니다. 그래서 모델 때문에 생긴 PD 척도 차이는 없어지고, 평가 구간의 실제 위험 변화는 승인율 변화로 드러납니다.
5. **주의: 학습 구간 PD 분포는 in-sample입니다.** 컷오프를 만드는 PD 분포는 모델이 학습한 데이터 위의 예측이라 Validation보다 낙관적일 수 있습니다. 이 편향은 fold 단계(fold Train PD)와 최종 단계(개발 구간 PD)에 같은 방식으로 들어가므로, 두 단계 사이에서는 일관됩니다.

### 3. 얻는 것과 한계

- **얻는 것**: 선택 규칙이 코드(`select_sharpe_optimal_approval_rate`)와 단위 테스트로 고정되고, 옮기는 값이 PD가 아닌 승인율 `q`라 모델 사이 PD 척도 차이에 흔들리지 않으면서, 평가 구간의 실제 위험 변화는 승인율로 드러난다.
- **한계**: pooled OOF에서 고른 최댓값은 여전히 낙관적이다. Fold 4 적용 결과와 OOT-36m으로 그 크기를 가늠한다. 모델 학습·OOF 예측 코드는 Stage 3에서 구현한다.

---

## 의사결정 5. `Default` 상태를 부도·종결로 포함 (P2-1, 2026-11-29 사용자 결정)

### 1. 고민한 지점

- `Default`(121일 이상 연체, 상각 직전)는 사실상 부도인데, 종결 상태를 `{Fully Paid, Charged Off}`로만 정의해 미종결로 빠졌다. 뒤쪽 구간일수록 `Default`가 많아 부도율이 한 방향으로 과소평가된다.

### 2. 선택한 이유

- 종결 상태 = `{Fully Paid, Charged Off, Default}`, 부도 라벨 = `{Charged Off, Default}` (`src/data_audit.py::DEFAULT_STATUSES`). `compute_cohort_maturity`, `preprocessing.py`의 필터·라벨, 01 노트북의 분할 요약·Fold 1 EDA가 같은 정의를 쓴다.
- `Late (16-30 / 31-120 days)`, `In Grace Period`, `Current`는 기존대로 제외한다. 제외 건수는 02 노트북(`count_excluded_unresolved_by_split`)에 보고한다: Train 0, Validation 10, Test 270, OOT-36m 510건.
- `Default` 대출의 MIRR은 기존 공식 그대로(현재까지 상환액, 데이터상 recoveries) 계산한다.
- 영향: Plan A `514,649 → 514,665`행(+16: Validation 3, Test 13), OOT-36m `598,227 → 598,380`행(+153), 개발 구간 `395,228 → 395,231`행. 01 노트북의 98% 성숙 컷오프(36m `2017-03`, 60m `2015-04`)와 시작월 `assert`는 그대로 통과했다. 개발 구간 부도율(Train 16.48%, Validation 18.25%)은 소수 둘째 자리까지 변하지 않았다.

### 3. 얻는 것과 한계

- **얻는 것**: Test·OOT 구간의 부도 과소평가가 줄고, 라벨 규칙이 상수 하나로 고정되었다.
- **한계**: 개발 구간 `Default` 3건은 60m 대출이 거의 만기까지 상환한 뒤 연체된 경우라 MIRR이 양수(평균 `+7.38%`)다. 부도 라벨과 수익률이 엇갈릴 수 있다. `Late (31-120)`은 대부분 결국 상각되지만 제외했으므로 뒤쪽 구간에 작은 생존 편향이 남는다.

---

## 의사결정 6. 포트폴리오 정의: 전체 대출, 미승인 = 국채(초과수익률 0) (P2-4, 2026-11-29 사용자 결정)

### 1. 고민한 지점

- 기존 샤프는 승인 대출만의 평균 / 대출 간 표준편차였다. 승인율을 낮출수록 기계적으로 유리해져(삭제된 벤치마크 셀의 이전 측정: Pooled Validation `Grade A` 단독 0.3616), 별도의 승인율 하한으로만 체리피킹을 막고 있었다.

### 2. 선택한 이유

- 평가 대상은 해당 구간의 **전체 대출**이다. 승인 대출은 실제 `excess_return`, 미승인 대출은 같은 만기의 발행 시점 국채에 투자한 것으로 보고 `excess_return = 0`을 준다. 샤프 = 전체 대출의 평균 / 표준편차(동일가중)다. 평균 = 승인율 × 승인 대출 평균이므로 승인율이 0으로 가면 샤프도 0으로 간다.
- 하나의 헬퍼(`src/returns.py::portfolio_excess_returns`)가 0으로 채운 배열을 만들고, `evaluate_portfolio_policy`, `block_bootstrap_sharpe_ci`, `select_sharpe_optimal_approval_rate`가 모두 이 배열을 쓴다. 승인 0건이면 전체가 0이라 표준편차가 0이 되어 샤프는 `NaN`(정의 불가)이다.
- 재투자율은 발행 시점 국채수익률을 유지한다. 그래야 미승인(국채) 대출의 초과수익률이 정확히 0이다.
- 승인 대출만의 평균 초과수익률·MIRR·부도율은 `approved_*` 필드로 진단용으로 남긴다. 최소 승인율 조건은 폐지했다(의사결정 3).
- 쓰이지 않던 금액가중(`weights`) 경로는 제거했다.

### 3. 얻는 것과 한계

- **얻는 것**: 극소수 승인으로 샤프를 부풀릴 수 없는 지표가 되었고, 모든 함수가 같은 정의를 쓴다. 같은 `Grade A` 단독(승인율 15.37%) 샤프는 이 정의에서 `0.1345`였다(삭제된 셀, 균등 분할 MIRR 기준 이전 측정).
- **한계**: 동일가중이라 대출 금액을 반영하지 않는다.

---

## 의사결정 7. 만기 혼합 연환산 MIRR의 왜곡 보고 (P2-3)

- 연환산 MIRR `(FV/P)^(12/H) - 1`은 원금 손실률이 같아도 60m 부도의 손실을 5년에 나눠 36m보다 작게 보이게 한다. 승인 정책이 60m을 더 고르면 샤프가 기계적으로 좋아질 수 있다.
- 대응: `compute_loan_mirr`에 비연환산 총수익률 `total_return = FV/P - 1`을 추가하고, 02 노트북과 Stage 3 결과에서 36m/60m을 항상 따로 보고한다. 개발 구간 평균 총수익률은 36m `+11.20%`, 60m `+22.22%`다(수평 기간이 달라 직접 비교하지 않는다).
- 한계: 36m·60m을 섞은 단일 샤프는 여전히 이 왜곡을 포함한다. 결론은 만기별 결과와 함께 해석한다.

---

## 의사결정 8. 정제 Parquet 캐시 출처 검증 및 Test 읽기 차단 (P2-6, P2-7)

- 각 Parquet 옆에 사이드카(`<parquet>.source_meta.json`, `data_loader`의 메타 경로·읽기 함수 재사용)를 쓴다. 내용은 원본 3개 파일의 source ID, `PLAN_A_SPLIT_BOUNDS`, OOT-36m 경계, `LABEL_RULE_VERSION`(Default 규칙 포함), 파일 크기다. 하나라도 다르거나 사이드카가 없으면 다시 빌드한다. 기존의 `issue_ym` 범위 검사는 이것으로 대체했다.
- `load_plan_a_development`는 `pd.read_parquet(..., filters=[("split_plan_a", "in", ["Train", "Validation"])])`로 읽어 Test 행을 메모리에 올리지 않는다.
