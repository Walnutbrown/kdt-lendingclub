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
4. **설명과 코드의 일치**
   - 노트북 마크다운과 결정 로그(`docs/`, 로컬 전용·Git 비추적)의 설명은 같은 노트북의 코드·출력, 그리고 이 문서 4장의 정의와 일치해야 한다.
   - `src/` 로직이나 평가 정의를 바꾸면, 그것을 설명하는 마크다운·결정 로그를 같은 변경 안에서 고친다.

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
   - 만기(36개월 / 60개월)별 발행월 코호트의 종결률(`Fully Paid` + `Charged Off` + `Default` 비율)을 기준으로 성숙도가 확보된 구간만 모델링·평가에 사용한다.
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
   - 현금흐름: 발행월부터 `last_pymnt_d`까지 매달 `installment`(원리금 균등상환)를 받고, 마지막 상환월에 잔액(조기상환 원금 등)을 받는다. 순회수금(`recoveries − collection_recovery_fee`)은 마지막 상환 +5개월(상각 시점 근사)에 받는다.
   - 재투자율은 발행월·만기에 대응하는 미국 국채수익률, 평가 기간은 max(만기, 실제 상환 기간)이다.
2. **포트폴리오와 샤프 지수(Sharpe Ratio)**
   - 평가 구간의 **전체 대출**이 포트폴리오다. 승인 대출은 실제 초과수익률, 미승인 대출은 같은 만기 국채에 투자한 것으로 보고 **초과수익률 0**을 준다.
   - 샤프 지수 = 전체 대출(개별 대출 단위) 초과수익률의 평균 / 표준편차 (동일가중). 이를 핵심 최적화·비교 지표로 사용한다.
3. **승인율 보고 (고정 하한 없음)**
   - 최소 승인율 하한은 두지 않는다. 미승인=0 정의가 저승인 정책에 이미 불이익을 주기 때문이다.
   - 모든 정책·임계값 비교에 승인율–샤프 곡선을 함께 보고하고, 최적점이 탐색 범위의 최저 승인율 끝이면 경고한다.
4. **부도 라벨**
   - `Fully Paid` = 0, `Charged Off`·`Default` = 1. 그 외 상태(`Current`, `In Grace Period`, `Late`)는 제외하고 구간별 제외 건수를 보고한다.
5. **모델·임계값 선택 절차**
   - 승인 규칙은 `PD ≤ t` 하나이며, 36m·60m 공통 단일 t를 쓴다.
   - 하이퍼파라미터는 Expanding Window CV의 평균 AUC/logloss로 튜닝한다.
   - (모델, 승인율 q)는 CV Validation OOF 예측에서 샤프 지수 최대로 선택한다. 각 fold에서는 q를 그 fold 모델의 fold Train PD 분포 q 분위수(PD cutoff)로 바꿔 fold Validation에 적용하고, fold별 실제 승인율을 보고한다.
   - 최종 모델은 개발 구간(Train + Validation) 전체로 재학습하고, q를 재학습 모델의 개발 구간 PD 분포에서 PD cutoff로 바꿔 고정한 뒤 Test에 1회 적용한다.
   - 승인율 q는 모델 사이의 PD 척도 차이를 없애는 번역에만 쓴다. 평가 구간에는 고정 PD cutoff를 적용하므로, 실제 위험 변화는 승인율 변화로 드러난다.
   - 보조 분류 지표(ROC-AUC, PR-AUC, Brier Score, Calibration)는 모델 품질 진단용으로 병행 확인한다.
