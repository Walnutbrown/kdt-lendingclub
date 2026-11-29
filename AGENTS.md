# LendingClub 신용평가모델 프로젝트 원칙 (AGENTS.md)

이 문서는 LendingClub 신용평가모델 프로젝트의 모든 코드, 노트북, 실험, 검증이 반드시 준수해야 하는 핵심 원칙을 정의한다.

---

## 1. 데이터 취득 및 캐시 무결성

1. **무로그인·무마운트 자동 다운로드**
   - 타인(팀원·조교님)이 Google Drive 로그인이나 `drive.mount()` 없이 공개 공유 폴더(`1YVagLoBJV08AF5SZ2u6N74tg1RMJIIEJ`)에서 필요한 원본 데이터를 자동으로 다운로드해 실행할 수 있어야 한다.
   - 개인 Google Drive 경로(`/content/drive/MyDrive/...`) 마운트 분기는 사용하지 않는다.
   - 데이터 경로 탐색 순서는 **(1) 명시적 환경변수(`LENDINGCLUB_DATA_PATH`) → (2) 로컬 캐시(`data/raw/<filename>`) → (3) 공개 공유 링크/폴더 `gdown` 자동 다운로드**로 단순화한다.
2. **캐시 버전(원본 파일 ID) 검증**
   - 로컬 캐시 파일을 재사용할 때는 사이드카 메타데이터(`.source_meta.json` 등)에 기록된 원본 파일 ID(또는 폴더 ID·파일 버전 식별자)가 현재 요청한 원본 ID와 일치하는지 반드시 확인한다.
   - 원본 파일 ID가 일치하지 않거나 메타데이터가 없어 출처가 불분명한 낡은 캐시 파일은 재사용하지 않고 다시 다운로드(또는 명시적 오류)한다.
   - 다운로드 결과가 HTML 에러 페이지(권한/쿼터 초과 등)인 경우 즉시 삭제하고 명확한 오류를 발생시킨다.
3. **원본 데이터 비추적**
   - 대용량 원본 CSV 및 정제 Parquet 파일은 Git에 커밋하지 않으며(`data/*`는 `.gitignore`로 차단), 코드와 재현 가능한 로더·정제 스크립트만 버전 관리한다.

---

## 2. 실행 방식 및 코드 구조

1. **단일 Colab 노트북 완주 가능성**
   - 최종 제출 파이프라인은 Google Colab 환경에서 **노트북 1개만 처음부터 끝까지(Run All)** 실행해 오류 없이 완주할 수 있어야 한다.
   - Colab 시작 셀은 저장소 clone/pull, `sys.path` 등록, 필수 패키지 설치를 자동으로 수행한다.
2. **핵심 로직의 `src/` 모듈 분리**
   - 데이터 로딩, 정제, 누수 차단 피처 필터링, 시간순 분할, MIRR·초과수익률·샤프지수 계산, 모델 학습·평가의 핵심 로직은 `src/` 모듈로 분리해 단위 테스트(`tests/`)로 검증한다.
   - 노트북은 실험 설정, `src/` 호출, 결과 표·시각화·해석에 집중한다.
3. **샘플 데이터 몰래 대체 실행 금지**
   - 모든 분석·EDA·학습·평가 노트북에서는 실제 데이터를 찾지 못했을 때 합성 스모크 샘플로 몰래 대체 실행하는 것(`allow_sample_fallback=True`)을 **엄격히 금지**한다.
   - 실제 데이터를 확보하지 못하면 즉시 `FileNotFoundError` 또는 `RuntimeError`로 실패해야 한다. (합성 샘플은 오직 `tests/` 단위 테스트의 명시적 검증 용도로만 허용한다.)

---

## 3. 신용평가 엄격성 (누수 및 왜곡 차단)

1. **시간순 분할 및 기간 중복 금지**
   - 데이터 분할은 반드시 발행월(`issue_d`) 기준의 **엄격한 시간순(Train → Validation → Test)** 으로 구성하며, 분할 구간 간 기간 중복이나 랜덤 셔플 분할을 금지한다.
   - 검증 안정성 확보를 위한 교차검증은 개발 구간(Train + Validation) 내부의 **전진 확장형 시계열 교차검증(Expanding Window Time-Series CV)** 을 원칙으로 하며, 최종 Test 구간은 절대 교차검증에 포함하지 않는다.
   - 동일 `id` 중복 행은 분할 전에 반드시 제거한다.
2. **최종 Test 단 1회 평가 원칙**
   - 피처 엔지니어링, 하이퍼파라미터 튜닝, 캘리브레이션, 승인 임계값(threshold) 최적화는 모두 **Train / Validation** 구간에서만 수행한다.
   - 최종 **Test** 구간은 모든 모델과 승인 정책이 완전히 확정된 이후 **단 1회**만 평가한다.
3. **만기 미성숙(Immaturity) 왜곡 차단**
   - `Current`, `In Grace Period`, `Late (16-30 days)`, `Late (31-120 days)` 등 아직 최종 상환/부도 결과가 확정되지 않은 미성숙 대출이 부도율과 수익률 계산을 왜곡하지 않도록 차단한다.
   - 만기(36개월 / 60개월)별 발행월 코호트의 종결률(`Fully Paid` + `Charged Off` 비율)을 기준으로 성숙도가 확보된 구간만 모델링·평가에 사용한다.
4. **심사 시점 이후 사후 정보(Post-Origination Leakage) 입력 금지**
   - 대출 심사·승인 시점에 알 수 없는 사후 정보는 모델 입력 피처로 절대 사용하지 않는다:
     - 상환·원리금 관련: `total_pymnt`, `total_pymnt_inv`, `total_rec_prncp`, `total_rec_int`, `total_rec_late_fee`, `out_prncp`, `out_prncp_inv`, `last_pymnt_d`, `last_pymnt_amnt`, `next_pymnt_d` 등
     - 회수·부도 처리 관련: `recoveries`, `collection_recovery_fee`, `debt_settlement_flag`, `settlement_*` 등
     - 사후 신용점수·신용조회: `last_fico_range_high`, `last_fico_range_low`, `last_credit_pull_d` 등
     - 채무조정(Hardship) 관련: `hardship_*`, `deferral_term`, `orig_projected_additional_accrued_interest`, `payment_plan_start_date`, `pymnt_plan` 등
     - 타깃 자체: `loan_status`
   - 사후 변수 중 현금흐름·수익률 계산에 필요한 변수(`total_pymnt`, `last_pymnt_d`, `recoveries` 등)는 **평가 전용(Evaluation-only)** 으로 엄격히 분리해 모델 입력 파이프라인에 절대 전달되지 않도록 코드 수준에서 차단한다.
5. **Train 전용 통계 적합(Fit-on-Train-Only)**
   - 결측치 대체(imputation), 스케일링, 범주형 인코딩(Target/WOE/Frequency 등), 이상치 클리핑, 변수 선택, EDA 단계의 피처-부도 상관관계·예측력 탐색 등 **모든 통계량 계산은 반드시 Train 구간에서만 수행**하고, Validation/Test에는 Train에서 학습된 변환기만 적용(`transform`)한다.

---

## 4. 비즈니스 평가 기준 (위험조정 초과수익률)

1. **대출별 수정내부수익률(MIRR) 및 초과수익률**
   - 개별 대출의 실제 현금흐름을 바탕으로 수정내부수익률(MIRR)을 산출하고, 해당 대출의 **발행월(`issue_d`)과 만기(3년/36개월 또는 5년/60개월)** 에 대응하는 미국 국채수익률(`us_treasury_3y_5y_monthly.csv`)을 차감한 **초과수익률(Excess Return)** 을 핵심 성과 지표로 사용한다.
2. **샤프 지수(Sharpe Ratio)**
   - 포트폴리오 수준의 위험 대비 보상 평가를 위해 승인된 대출 포트폴리오의 초과수익률 기반 **샤프 지수**를 핵심 최적화·비교 지표로 사용한다.
3. **최소 승인율 조건(Minimum Approval Rate Constraint)**
   - 극소수의 초우량 대출만 승인해 샤프 지수를 인위적으로 부풀리는 왜곡을 방지하기 위해, 모든 정책·임계값 비교 시 **최소 승인율 조건**을 함께 검증·보고한다.
   - 보조 분류 지표(ROC-AUC, PR-AUC, Brier Score, Calibration)는 모델 품질 진단용으로 병행 확인한다.
