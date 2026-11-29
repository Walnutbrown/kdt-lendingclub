# 노트북 00~02 데이터사이언스 리뷰 (핸드오프용)

- 대상: `notebooks/00_colab_setup_test.ipynb`, `01_eda_and_data_audit.ipynb`, `02_clean_parquet_and_mirr_eval.ipynb` 및 이들이 호출하는 `src/data_audit.py`, `src/preprocessing.py`, `src/returns.py`
- 기준: `AGENTS.md` (누수 차단, 시간순 분할, Test 1회 평가, 성숙도, MIRR·샤프)
- 리뷰 날짜: 2026-11-29 / 리뷰만 수행했고 코드는 수정하지 않았다.
- 심각도: **P1** = 평가 결론이나 원칙 준수에 영향, 다음 단계 전에 수정 / **P2** = 수치 편향·정합성 위험, Stage 3 전에 수정 권장 / **P3** = 정리·위생

## 0. 검증 완료 항목 (다시 확인할 필요 없음)

| 항목 | 근거 |
|---|---|
| 사후 누수 23개 컬럼은 CSV 읽기 단계(`usecols`)에서 제외됨 | `preprocessing.py:401-410` |
| 평가 전용 컬럼과 모델 피처가 코드로 분리됨 | `get_feature_columns()`가 `ALL_EVAL_ONLY_COLS`·`STAGE1_DROP_COLS` 제외, 02 셀 3에서 `isdisjoint` 확인 |
| 원본 train/test CSV는 같은 기간의 랜덤 분할임 → 합친 뒤 시간순 재분할한 판단이 맞음 | 01 셀 7: 두 파일의 상태 비율·연도 분포가 같음 |
| 중복 id 0건 (파일 내·파일 간), 배너 1행, 비정책 2,749행 제거 | 01 셀 4 |
| 국채 조인 누락 0건, 단위 변환(%→소수) 정상, 만기별 3y/5y 매칭 | `load_treasury_rates`, 02 셀 3 |
| `total_pymnt = prncp + int + late_fee + recoveries` 항등식 확인 후 recoveries 이중계산 없음 | `returns.py:128-130`, `docs/stage2_decision_log.md:40` |
| 타깃을 쓰는 EDA(AUC·Spearman·범주별 부도율·상관)는 Fold 1 Train 안에서만 수행 | 01 셀 16 `assert` |
| 02의 벤치마크는 개발 구간만 사용하고 Test 행이 있으면 예외를 냄 | `returns.py:512` |
| 성숙 컷오프·시작월이 상수와 `assert`로 연결됨 | 01 셀 11, 셀 14 |

현재 모델 입력 경로로 사후 정보가 들어가는 **직접 누수는 발견되지 않았다.** 아래 항목은 평가 설계·해석·정합성 문제다.

---

## P1

### P1-1. 분할 설계 표에 Test·OOT 구간의 타깃 통계가 노출되고, 의사결정 근거로 쓰임
- 위치: 01 셀 11 (`summarize_split_plan` 출력의 `default_rate_pct`), 01 셀 10 마크다운, 01 셀 8 (연도별 `pct_co`, `resolved_default_rate_pct`에 2015년 이후 포함)
- 문제:
  - Plan A Test 부도율 19.05%, OOT-36m 부도율 15.32%, Plan B Val/Test 부도율(= OOT 기간)이 출력되어 있다.
  - 셀 10 마크다운은 "Train 16.48% → Val 18.25% → **Test 19.05%**"를 근거로 "캘리브레이션은 Validation 기준"을 정했다. Test 타깃을 보고 정책을 정한 형태라서 AGENTS 3.2(Test 단 1회 평가)와 맞지 않는다.
  - OOT-36m은 "정책 확정 후에만 평가"한다고 적혀 있지만, 이미 타깃 분포가 노출되었다.
- 수정:
  1. `summarize_split_plan` 출력에서 Test·OOT 행(Plan B Val/Test 포함)의 `default_rate_pct`를 빼거나 `NaN`으로 가린다. 건수·종결률·만기 비중은 구조 정보라 유지해도 된다.
  2. 셀 8 연도별·월별 표에서 `>= 2015-01` 행의 부도 관련 컬럼(`pct_co`, `resolved_default_rate*`)을 가린다. 성숙도 판단에는 `resolved_rate`, `pct_current`만 있으면 된다.
  3. 셀 10 근거 문장을 "Train → Validation 부도율 상승(16.48 → 18.25)"까지만 쓰도록 고친다.
  4. 결정 로그(`docs/stage1_decision_log.md`)에 "Test·OOT 타깃 통계는 탐색 중 한 번 출력되었으나 분할·정책 결정에 쓰지 않음"을 투명하게 적는다.
- 완료 기준: 01 노트북 출력 어디에도 `issue_ym >= 2015-01` 구간의 부도율·MIRR이 없다.

### P1-2. Stage 3 선택 기준을 "Sharpe 최대 (모델, PD threshold) 선택"으로 바로잡고, 선택 절차를 코드로 고정
- **팀 의도 (2026-11-29 사용자 확인)**: 벤치마크 샤프를 넘기는 것이 목표가 아니다. **최소 승인율(20%)을 지키면서 Sharpe가 가장 높게 나오는 PD threshold와 모델을 고르는 것**이 선택 기준이다.
- 현재 상태: 모델 학습, PD 예측, threshold 탐색 코드가 없다. `returns.py`에는 고정 등급 컷오프 벤치마크만 있다. 02 셀 10 마크다운 3번은 "벤치마크 CI 상한 초과"를 목표로 적고 있어 의도와 다르다.
- 위험:
  - 여러 (모델, threshold) 중 최댓값을 고르면 선택된 Sharpe가 낙관적으로 부풀려진다(선택 편향). 선택에 쓴 Sharpe를 그대로 성능으로 보고하면 안 된다.
  - Loan-IID CI가 Block CI보다 약 4~5배 좁다 (All Approved IID 폭 0.010 vs Block 폭 0.053). IID CI는 근거로 쓰지 않는다.
  - Test는 4개월이라 issue-month block bootstrap의 클러스터가 4개뿐이다. Test CI는 참고용이다.
- 수정 (P1 범위 = 기준 정의 + 선택 함수 + 테스트, 모델 학습 자체는 Stage 3):
  1. `src/returns.py`에 `select_sharpe_optimal_threshold(pd_scores, excess_returns, *, min_approval_rate=0.20, grid=...)`를 추가한다. 규칙은 "PD <= t 이면 승인"이다. 후보 t는 PD 분위수 grid로 만든다. 승인율 >= min_approval_rate인 후보만 남기고, 그중 Sharpe 최대를 반환한다. 반환값은 t, 승인율, Sharpe, 그리고 전체 곡선(DataFrame)이다. 조건을 만족하는 후보가 없으면 예외를 낸다. 합성 데이터 단위 테스트를 포함한다.
  2. 선택 절차 (02 셀 10 마크다운과 결정 로그에 명시):
     - 각 모델의 PD는 4-fold Expanding CV의 **fold별 OOF 예측**으로 얻는다. 각 fold의 Train에서만 fit한다.
     - threshold는 **4개 Validation fold를 합친 OOF 예측**에서 위 함수로 정한다. Test는 쓰지 않는다.
     - 모델 간 비교는 각 모델의 최적 threshold에서 얻은 pooled-OOF Sharpe로 한다. fold별 Sharpe와 발행월 block-bootstrap CI를 함께 보고한다.
     - 선택 편향 완화: threshold를 고를 때 PD 값이 아니라 **승인율 분위수**로 정해 두는 방식과, Fold 1~3에서 고른 threshold를 Fold 4에 적용한 Sharpe를 함께 보고한다.
  3. 등급 컷오프 벤치마크는 **선택 기준이 아니라 보조 비교**로 격하한다. 비교할 때는 `src/returns.py`에 paired block bootstrap(같은 월 리샘플을 두 정책에 같이 적용해 ΔSharpe CI 계산)을 추가해 사용한다.
  4. Test는 확정된 (모델, threshold)로 1회만 평가한다. 점추정과 OOT-36m(23개월) 결과를 주 근거로 쓰고, Test 4개월 CI는 "참고용, 클러스터 4개"로 표시한다. IID CI는 표에서 빼거나 "과소추정"으로 표시한다.
- 완료 기준: 02 셀 10의 Stage 3 기준 문장이 위 절차로 바뀌어 있다. 새 함수 2개(threshold 선택, paired ΔSharpe)에 테스트가 있고 `pytest tests/`가 통과한다.

---

## P2

### P2-1. 미종결 대출 제외로 생기는 비대칭 생존 편향
- 위치: `preprocessing.py:424-426` (`MATURE_RESOLVED_STATUSES`만 남김)
- 실측 (이번 리뷰에서 원본 재집계):

| 구간 | Current | In Grace | Late 16-30 | Late 31-120 | Default |
|---|---|---|---|---|---|
| Plan A Val | 4 | 1 | 0 | 5 | 3 |
| Plan A Test | (가림) | (가림) | (가림) | (가림) | (가림) — 총 283 |
| OOT-36m | (가림) | (가림) | (가림) | (가림) | (가림) — 총 663 |

- 문제: `Default`(121일 이상 연체, 상각 직전)는 부도인데 `MATURE_RESOLVED_STATUSES = {"Fully Paid", "Charged Off"}`(`data_audit.py:74`) 정의 때문에 미종결로 분류되어 빠졌다. 이 때문에 뒤쪽 구간의 부도율이 체계적으로 과소평가된다.
- **결정 (2026-11-29 사용자 확인)**: `Default`를 부도(`target_default = 1`)이자 종결 상태로 포함한다. `Late (31-120)`, `Late (16-30)`, `In Grace Period`, `Current`는 기존대로 제외하고, 구간별 제외 건수를 02 노트북에 보고한다.
- 수정:
  1. 종결 상태 정의에 `Default`를 추가하고, 부도 라벨은 `loan_status in {"Charged Off", "Default"}`로 바꾼다. 이 정의를 쓰는 곳(`compute_cohort_maturity`, `preprocessing.py`의 필터·라벨, 01 노트북의 분할 요약)을 모두 바꾼다.
  2. Default 대출의 MIRR은 기존 공식 그대로 계산한다(현재까지 상환액, recoveries는 데이터 값이며 대부분 0).
  3. 01 노트북의 98% 성숙 컷오프(36m `2017-03`, 60m `2015-04`)와 시작월 `assert`가 그대로 통과하는지 확인한다. 컷오프가 바뀌면 멈추고 보고한다(분할 경계 변경은 팀 결정 사항).
  4. 정제 Parquet를 다시 빌드한다(`force_rebuild=True`). 행 수 변화를 결정 로그에 적는다.

### P2-2. (삭제) 투자자 서비스 수수료
- 원본 데이터에 수수료 컬럼이 없으므로 반영하지 않는다 (2026-11-29 사용자 결정). 수익률은 수수료 차감 전 기준이다.

### P2-3. 만기가 다른 대출을 연환산 MIRR로 섞어 비교할 때 생기는 왜곡
- 위치: `returns.py:175` (`(FV/P)^(12/H) - 1`)
- 문제: 원금 손실률이 같아도 60개월 대출은 손실이 5년으로 나뉘어 연환산 MIRR이 0에 더 가깝다. 따라서 60m 부도의 연환산 손실이 36m보다 작게 보인다. 승인 정책이 60m 대출을 더 고르면 샤프가 기계적으로 좋아질 수 있다.
- 수정: 만기별(36m/60m) 샤프를 항상 따로 보고하고, 보조 지표로 비연환산 총수익률 `FV/P - 1`도 보고한다. 결정 로그에 이 한계를 적는다.

### P2-4. 포트폴리오 정의 변경: 미승인 대출은 국채 투자(초과수익률 0)로 포트폴리오에 포함
- 위치: `returns.py` `evaluate_portfolio_policy`, `bootstrap_sharpe_ci`, `block_bootstrap_sharpe_ci`, `evaluate_naive_benchmarks_cv`, P1-2에서 추가된 threshold 선택·paired ΔSharpe 함수, 02 셀 5·8·10
- 기존 문제: 샤프 = 승인 대출만의 평균 / 대출 간 표준편차. 승인율을 낮출수록 유리해진다.
- **결정 (2026-11-29 사용자 확인)**: 평가 대상은 해당 구간의 **전체 대출**이다. 승인 대출은 실제 `excess_return`, 미승인 대출은 같은 만기의 발행 시점 국채에 투자한 것으로 보고 `excess_return = 0`을 준다. 샤프 = 전체 대출의 평균 / 표준편차(동일가중)다.
  - 결과: 평균 = 승인율 × 승인 대출 평균 초과수익률이 된다. 승인율이 0에 가까워지면 샤프도 0으로 수렴하므로 "극소수 승인으로 샤프 부풀리기"가 지표 자체에서 막힌다. 최소 승인율 20% 조건은 안전장치로 그대로 유지·보고한다.
  - 재투자율은 발행 시점 국채수익률을 유지한다. 그래야 미승인(국채) 대출의 초과수익률이 정확히 0이 된다.
- 수정:
  1. `evaluate_portfolio_policy`의 샤프 계산을 `np.where(approved, excess, 0.0)`의 전체 평균·표준편차로 바꾼다. 출력에 승인 대출만의 평균 초과수익률·부도율도 진단용으로 남긴다(필드 이름으로 구분).
  2. IID·block bootstrap, 벤치마크 CV, threshold 선택, paired ΔSharpe가 모두 같은 정의를 쓰도록 맞춘다(마스크를 받아 0으로 채운 배열을 공통으로 쓴다). 함수마다 정의를 따로 구현하지 않는다.
  3. 보조 지표로 **발행월별 포트폴리오 초과수익률(위 정의의 월 평균)의 시계열 샤프**(월 간 평균/표준편차)를 추가해 함께 보고한다. 거시 위험을 반영하는 지표이며, 월 수가 적다는 점(pooled CV 13개월)을 표기한다.
  4. 쓰이지 않는 `weights`(금액가중) 경로는 제거한다. 테스트도 같이 정리한다.
  5. 02 노트북을 다시 실행하고, 벤치마크 표가 새 정의로 바뀐 것과 Grade A 단독 진단 결과를 갱신한다. 02 마크다운과 `docs/stage2_decision_log.md`에 새 정의와 그 이유를 적는다.
  6. 테스트: 미승인 0 처리, 전체 승인이면 기존 결과와 같음, 승인 0건이면 샤프 NaN 또는 0 처리 규칙 명시, 승인율 → 0 일 때 샤프 → 0.

### P2-5. 분할 경계를 정하는 핵심 로직이 노트북 안에만 있음
- 위치: 01 셀 8 (성숙월 찾는 루프), 01 셀 11 `find_last_mature_ym`, `summarize_split_plan`
- 문제: 같은 로직이 셀 8과 셀 11에 두 번 있고, 분할 경계를 결정하는 코드인데 `src/`에 없어 테스트되지 않는다 (AGENTS 2.2).
- 수정: `find_last_mature_ym`을 `src/data_audit.py`로 옮기고 단위 테스트를 추가한다. 셀 8 루프는 이 함수를 임계값별로 호출하도록 바꾼다.

### P2-6. 정제 Parquet 캐시가 원본 출처를 검증하지 않음
- 위치: `preprocessing.py:355-367`
- 문제: 캐시 유효성은 `issue_ym` 범위만 본다. 원본 파일 ID가 바뀌거나, MIRR·라벨 규칙(P2-1)이 바뀌어도 이전 Parquet를 그대로 재사용한다. AGENTS 1.2의 취지(출처 불분명 캐시 재사용 금지)와 맞지 않는다.
- 수정: Parquet 옆에 사이드카 메타(원본 파일 ID, `PLAN_A_SPLIT_BOUNDS`, 라벨 규칙 버전)를 쓰고, 불일치하면 다시 빌드한다. 이미 있는 `data_loader`의 메타 패턴을 재사용한다.

### P2-7. 개발 구간 로더가 Test 행 전체(타깃 포함)를 메모리에 올림
- 위치: `preprocessing.py:483` (`pd.read_parquet(plan_a_path)` 후 필터)
- 문제: 결과는 맞지만 Test 봉인이 관례에만 의존한다.
- 수정: `pd.read_parquet(path, filters=[("split_plan_a", "in", ["Train", "Validation"])])`로 읽기 단계에서 제외한다.

---

## P3 (Stage 3 착수 시 함께 정리)

1. **구조적으로 비어 있는 피처 28개를 고정 목록으로 제거**: `open_acc_6m`, `il_util`, `all_util`, `sec_app_*`, `*_joint` 등은 Plan A 전 기간(2015-12 이전)에 값이 없다. Fold 1 Train 결과(01 셀 17)를 근거로 Train 기준으로 판정해 제거한다. 현재 `get_feature_columns()`는 100개를 그대로 반환한다.
2. **날짜형 피처 변환**: `earliest_cr_line`(datetime), `sec_app_earliest_cr_line`(문자열)이 그대로 피처 목록에 있다. `issue_d` 대비 개월 수로 바꾸고 원본은 제거한다. 원본 날짜를 트리 모델에 넣으면 발행 시점(vintage) 정보가 새어 들어간다.
3. **완전 중복 쌍 정리**: `fico_range_low/high`(corr 1.0) → `fico_avg` 하나로. `num_sats`≈`open_acc`, `num_rev_tl_bal_gt_0`≈`num_actv_rev_tl`.
4. **`mths_since_*` 결측의 의미**: 결측은 "사건 없음"이다. 중앙값 대체가 아니라 결측 지시변수 + 큰 값 대체를 Train에서만 적합한다.
5. **`zip_code`(고카디널리티)**: 타깃 인코딩을 쓴다면 반드시 fold 안에서 적합한다.
6. **미사용 import 제거**: 01 `EVALUATION_ONLY_COLS`, `POST_ORIGINATION_LEAKAGE_DROP_COLS`; `data_audit.ORIGINATION_ALSO_USED_IN_EVAL`(어디서도 안 씀).
7. **하드코딩 제거**: 02 셀 8 `"2013-12"`, `"2014-12"` → `PLAN_A_EXPANDING_CV_FOLDS[0]["val_start"]`, `[-1]["val_end"]`.
8. **MIRR 가정 민감도**: 정기 상환을 균등 분할로 가정해서 조기상환 대출의 MIRR이 아주 약간 높게 나온다(재투자율이 ~1%라 영향은 작음). `recovery_lag_months=6`은 3/12개월로 민감도를 한 번 보고한다.
9. **Colab 완주 근거**: 00은 Colab 출력, 01·02는 로컬 출력이다. AGENTS 2.1(노트북 1개 Run All 완주)은 아직 충족 근거가 없다. 최종 단일 노트북을 만들 때 Colab 실행 출력을 남긴다.
10. **해석상 한계 명시**: Train 대출의 결과는 실제로는 2015~2019년에야 확정되므로, 이 백테스트는 "결과를 이미 아는" 낙관적 설정이다. Test 대출과 Train 라벨이 같은 거시 기간을 공유한다는 점도 결론 절에 한 줄 적는다.
11. 시작월 도출용 결측률 스캔(01 셀 14)이 Plan A Train 종료(2014-08)까지 보므로 Fold 1~3 Validation 월의 X가 포함된다. 타깃을 안 쓰는 X 통계라 허용 범위이지만, 엄격히 하려면 Fold 1 Train 종료까지로 줄여도 결과(2012-09)가 같은지 확인만 한다.

---

## 작업 순서 제안
1. P1-1·P1-2 (완료 후) → 2. P2-1 Default 라벨 → 3. P2-6 캐시 메타 (P2-1 변경이 캐시에 반영되도록) → 4. P2-4 포트폴리오 정의 → 5. P2-3 만기별 보고 → 6. P2-5·P2-7 → 7. P3.
각 단계 후 `pytest tests/` 통과와 02 노트북 재실행 결과(벤치마크 표 변화)를 확인한다.
