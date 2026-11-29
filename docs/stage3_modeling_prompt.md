LendingClub 신용평가 프로젝트의 Stage 3(모델링과 승인 정책 선택)을 구현해 줘.
저장소: /Users/jeong-ingyeong/Desktop/서울대/KDT/통계/팀플/kdt-lendingclub (브랜치 stage2-eval-pipeline)

## 먼저 읽을 것
1. AGENTS.md 전체. 특히 2장(노트북·src 분리, 2.4 설명과 코드 일치), 3장(시간순 분할, Test 1회, Fit-on-Train-only), 4장(MIRR, 전체 대출 포트폴리오 Sharpe, 부도 라벨, 4.5 선택 절차)
2. docs/stage2_decision_log.md의 Stage 3 절차 부분, notebooks/02_clean_parquet_and_mirr_eval.ipynb의 마지막 마크다운 셀(Stage 3 절차, "왜 PD 값이 아니라 승인율 분위수로 옮기는가")
3. 이미 있는 코드. 다시 만들지 말고 그대로 쓴다.
   - src/preprocessing.py: build_stage1_parquets, load_plan_a_development(Test 행을 읽지 않음), get_feature_columns(평가 전용·누수 컬럼 제외)
   - src/data_audit.py: PLAN_A_EXPANDING_CV_FOLDS(4-fold expanding window 경계)
   - src/returns.py: compute_loan_mirr, portfolio_excess_returns, compute_sharpe_ratio, evaluate_portfolio_policy, block_bootstrap_sharpe_ci, select_sharpe_optimal_approval_rate

## 목표
개발 구간(2012-09~2014-12) 안에서 "과거로 학습하고 다음 기간에 적용"을 4번 반복했을 때, 전체 대출 포트폴리오 Sharpe(미승인 대출은 국채 투자로 보고 초과수익률 0)가 가장 높은 (모델, 하이퍼파라미터, 승인율 q)를 하나 고른다. 그다음 최종 모델과 PD cutoff를 확정한다. Test와 OOT-36m 평가는 하지 않는다(아래 "중단 지점").

## 후보 모델과 하이퍼파라미터 (작게 유지)
- 규제 로지스틱(LASSO/Ridge/ElasticNet을 한 종류로): C ∈ {0.01, 0.1, 1}, l1_ratio ∈ {0, 0.5, 1}, solver="saga"
- XGBoost: max_depth ∈ {3, 5}, n_estimators ∈ {300, 600}, min_child_weight ∈ {1, 10}, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8
- RandomForest: n_estimators=300, max_depth ∈ {8, 16}, min_samples_leaf ∈ {50, 200}, max_features="sqrt", max_samples=0.5
- XGBoost에 Validation 기반 early stopping은 쓰지 않는다. n_estimators는 grid로만 정한다.
- seed를 고정하고 n_jobs=-1을 쓴다.

## 피처 전처리 (모든 통계는 각 fold의 Train에서만 fit)
- 입력은 get_feature_columns(dev_df.columns)의 결과만 쓴다. 평가 전용 컬럼(total_pymnt, last_pymnt_d, rf_rate, target_default 등)이 들어가지 않았는지 assert로 확인한다.
- fold Train에서 결측률 95% 초과이거나 분산이 0인 컬럼은 제거한다(sec_app_*, *_joint, open_acc_6m 등이 해당).
- earliest_cr_line은 issue_d 대비 개월 수(credit_history_months)로 바꾸고 원본 날짜는 제거한다. 날짜 원본을 그대로 넣지 않는다.
- fico_range_low/high는 평균 하나(fico_avg)로 합친다.
- zip_code는 1차 버전에서 제거한다(고카디널리티, addr_state가 지역 정보를 대신함).
- emp_length는 순서형 숫자로 바꾼다. 나머지 저카디널리티 범주는 one-hot으로 바꾼다.
- 결측: 로지스틱과 RF는 결측 지시변수 + Train 중앙값으로 채우고, 로지스틱은 표준화한다. XGBoost는 NaN을 그대로 넣는다.
- sklearn Pipeline/ColumnTransformer로 묶어서 fold마다 fit하고, Validation에는 transform만 적용한다.

## 절차
1. dev_df = load_plan_a_development(...)를 읽고 compute_loan_mirr(dev_df)로 excess_return을 계산한다. 타깃은 target_default다.
2. 후보 설정마다 4개 fold를 돈다. fold Train에서 fit하고 다음을 저장한다.
   - fold Validation의 PD(OOF PD), logloss, AUC
   - 같은 모델로 계산한 fold Train의 PD(train_pd_by_fold, cutoff 계산용)
3. 모델 종류마다 4-fold 평균 logloss가 가장 낮은 하이퍼파라미터를 고른다. 설정별 평균·fold별 logloss와 AUC 표를 남긴다.
4. 모델 종류별 대표 설정에 대해 select_sharpe_optimal_approval_rate(val_pd, val_excess, val_fold, train_pd_by_fold)를 호출한다. 모델별 최적 q, pooled Sharpe, at_low_edge, fold별 실제 승인율을 얻는다. pooled Sharpe가 가장 높은 (모델, q)를 고른다.
5. 함께 보고할 것
   - 모델별 승인율–Sharpe 곡선(그래프 하나에 모델별 선)
   - 고른 q에서 fold별 Sharpe와 실제 승인율
   - 고른 q에서 pooled Validation Sharpe의 발행월 block bootstrap 95% CI
   - 선택 낙관 편향 점검: Fold 1~3만 합쳐 q를 다시 고르고 Fold 4에 적용한 Sharpe
   - 진단용 분류 지표(OOF 기준 ROC-AUC, PR-AUC, Brier, calibration 곡선). 이 지표는 선택에 쓰지 않는다.
   - 36m/60m 별 Sharpe
6. 최종: 고른 모델과 하이퍼파라미터로 개발 구간 전체를 다시 학습한다. PD cutoff = 재학습 모델의 개발 구간 PD 분포의 q 분위수로 계산해 고정한다. 모델, 전처리기, cutoff, q를 data/models/에 저장하고 같은 폴더에 메타데이터 JSON(설정, seed, 학습 기간)을 둔다.

## 중단 지점 (중요)
Test(2015-01~04)와 OOT-36m 데이터는 읽지도 평가하지도 않는다. 확정된 모델과 cutoff를 받아 Test·OOT에 한 번 적용하는 함수(evaluate_frozen_policy 같은 것)는 만들고 합성 데이터 테스트만 한다. 실제 실행은 사용자 승인 후에 한다. 노트북에는 실행하지 않는 마크다운 안내만 둔다.

## 산출물
- src/modeling.py: 전처리 파이프라인, 후보 설정 정의, fold 실행기(OOF PD와 fold Train PD 반환), 최종 재학습과 cutoff 계산, 동결 정책 평가 함수. 핵심 로직은 모두 여기에 둔다.
- tests/test_modeling.py: 합성 데이터로 테스트한다. fold Train에서만 fit하는지(Validation 통계가 전처리에 쓰이지 않음), 평가 전용 컬럼 차단, OOF PD가 대출당 하나인지, cutoff = q 분위수인지 확인한다.
- notebooks/03_modeling_and_selection.ipynb: 02와 같은 Colab 시작 셀로 시작하고, src 호출, 표, 그래프, 해석으로 구성한다. "왜 PD 값이 아니라 승인율 분위수로 옮기는가" 마크다운 블록을 PD cutoff 계산 코드 바로 위에 둔다(02 노트북의 문안 재사용). 로컬 실제 데이터로 Run All을 실행해 출력을 남긴다.
- docs/stage3_decision_log.md: 기존 결정 로그 형식을 따른다. 후보·grid·선택 결과·한계를 적는다.
- requirements.txt에 scikit-learn과 xgboost를 추가한다(버전 하한만).

## 지켜야 할 것
- AGENTS.md는 수정하지 않는다. git commit·push 하지 않는다. 기존 src 함수의 동작을 바꿔야 하면 바꾸지 말고 이유와 함께 보고한다.
- 실제 데이터가 없으면 합성 샘플로 대체하지 말고 오류로 멈춘다.
- 노트북 마크다운과 결정 로그의 설명은 코드·출력과 일치시킨다(AGENTS 2.4).
- Colab 메모리(약 12GB)에서 돌아가게 한다. 개발 구간은 약 40만 행이다. RF가 너무 느리면 grid를 줄이고 그 사실을 보고한다.
- Python은 /opt/anaconda3/bin/python을 쓴다. xgboost가 없으면 `/opt/anaconda3/bin/python -m pip install xgboost`로 설치해도 된다. 그 외 패키지 설치는 하지 않는다.
- 테스트 실행: /opt/anaconda3/bin/python -m pytest tests/ -q

## 최종 보고 (한국어)
바뀐 파일과 한 줄 설명, 새 함수 시그니처, pytest 결과, 모델별 최적 하이퍼파라미터와 평균 logloss/AUC, 모델별 최적 q와 pooled Sharpe, 선택 결과, Fold 1~3 → Fold 4 점검 결과, block CI, fold별 승인율, 실행 시간, 하지 못한 것과 이유.
