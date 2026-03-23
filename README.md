# 허들허들 — Resort F&B Weekly Demand Forecast

> 리조트 식음업장 메뉴별 주간 수요 예측 | LightGBM Hurdle Model + Soft Gating

---

## 프로젝트 배경

리조트 식음업장은 계절, 요일, 투숙객 수, 행사 일정 등 다양한 외부 요인의 영향을 받아 수요 변동성이 매우 크다. 특히 **메뉴별 매출 0인 날의 비율이 평균 52.6%** 에 달하는 Zero-Inflated 구조를 가지고 있어, 단순 회귀 모델로는 "매출이 없는 날"과 "매출이 소량 발생한 날"을 구분하기 어렵다.

본 프로젝트는 실제 리조트 식음업장 데이터를 기반으로 **영업장·메뉴 단위의 향후 1주일(+1~+7일) 매출 수량을 예측**하는 AI 모델을 개발하고 그 실효성을 검증한다.

---

## 핵심 접근: Hurdle Model

Zero-Inflated 데이터의 구조적 특성을 반영하기 위해 예측을 두 단계로 분리한다.

```
Input
  └─► [1단계] LightGBM Classifier → P(매출 > 0) 분류
        └─► [Soft Gating] 확률을 연속 가중치로 변환
              └─► [2단계] LightGBM Regressor → log1p(매출수량) 회귀
                    └─► 최종 예측값 = gate_weight × expm1(reg_pred)
```

| 단계 | 역할 | 모델 | 손실함수 |
|------|------|------|----------|
| 1단계 | 매출 발생 여부 분류 | LGBMClassifier | binary_logloss |
| 2단계 | 매출 수량 예측 | LGBMRegressor | RMSE (log1p space) |

### Soft Gating

단순 threshold 이진 분리 대신, 분류 확률을 연속적인 가중치로 활용한다. 매출 빈도가 낮은 메뉴에서의 과도한 0 예측과 불연속적인 값 변화를 방지한다.

```python
gate_weight = α × P(sale) + (1 - α) × 1  # linear soft gate
final_pred  = gate_weight × reg_pred
```

---

## 데이터

| 구분 | 내용 |
|------|------|
| 학습 데이터 | 영업장별 메뉴 단위 일별 매출수량 (`train.csv`) |
| 추론 데이터 | 10개 예측 기간 파일 (`TEST_00.csv` ~ `TEST_09.csv`) |
| 외부 데이터 | 일별 기온(`temperature.csv`), 강수량(`rain_day.csv`) |
| 주요 컬럼 | `영업일자`, `영업장명`, `메뉴명`, `매출수량` |

**데이터 특성**
- 전체 193개 메뉴 중 109개(56%)가 관측 기간 절반 이상을 무매출로 기록
- 연속 무매출 구간 평균 4.5일 / 최대 342일
- 업장별 무매출 비율 편차 존재 (포레스트릿 0.421 ~ 연회장 0.661)
- 매출수량 분포 왜도 7.73 → log1p 변환 후 0.913으로 개선

---

## 피처 엔지니어링

| 카테고리 | 피처 |
|----------|------|
| 날짜 기반 | `day_of_week`, `month`, `is_weekend`, `is_holiday`, 계절 |
| 메뉴 기반 | 메뉴 타입 분류, 메뉴명 정규화 key |
| 업장 기반 | 성수기 월 맵, 업장별 매출 통계, lag 통계 |
| 날씨 기반 | `temp_avg`, `temp_min`, `temp_max`, `rain_mm`, `rain_log1p`, `is_rain` |
| 시계열 기반 | lag features, rolling mean/std (단기·장기) |

---

## 모델 구성

### 하이퍼파라미터

**Classifier (1단계)**

| 파라미터 | 값 |
|----------|----|
| n_estimators | 2000 |
| learning_rate | 0.03 |
| num_leaves | 63 |
| subsample | 0.8 |
| colsample_bytree | 0.8 |
| early_stopping_rounds | 100 |

**Regressor (2단계)**

| 파라미터 | 값 |
|----------|----|
| n_estimators | 4000 |
| learning_rate | 0.03 |
| num_leaves | 127 |
| subsample | 0.8 |
| colsample_bytree | 0.8 |
| target_transform | log1p |
| early_stopping_rounds | 150 |

### Weather ON / OFF 앙상블

날씨 데이터 가용성에 따른 예측 안정성 확보를 위해 날씨 피처 포함(ON) / 미포함(OFF) 모델을 각각 학습한 뒤, **업장 단위로 앙상블**하여 최종 예측에 활용한다.

### 추론 방식

향후 7일 예측은 **재귀 예측(recursive prediction)** 방식으로 수행한다. 직전 예측값을 다음 스텝의 lag feature로 활용하며, 포레스트릿 업장 전용 규칙(`apply_forestreet_rules`) 등 업장별 도메인 규칙을 별도 적용한다.

---

## 평가 지표

- **SMAPE** (Symmetric Mean Absolute Percentage Error) — 메뉴·업장 단위로 산출 후 평균
- 매출 0인 경우 SMAPE 계산에서 제외 (대회 규칙 기준)

---

## 프로젝트 구조

```
resort-fnb-demand-forecast/
│
├── README.md
│
├── data/
│   └── raw/
│       ├── train/
│       │   ├── train.csv                 # 전체 학습 데이터
│       │   └── 영업장분리/               # 업장별 분리 파일
│       └── test/
│           └── TEST_00.csv ~ TEST_09.csv # 추론 기간 파일
│
├── src/
│   ├── FINAL_LGBM.ipynb                  # 전체 파이프라인 (EDA → 학습 → 추론)
│   └── data/
│       ├── train/train.csv
│       ├── test/TEST_*.csv
│       ├── temperature.csv               # 외부 기온 데이터
│       ├── rain_day.csv                  # 외부 강수 데이터
│       └── sample_submission.csv
│
├── reports/
│   └── eda_summary.mc                    # EDA 요약
│
├── requirements.txt
└── .gitignore
```

---

## 실행 방법

```bash
# 의존성 설치
pip install -r requirements.txt

# 전체 파이프라인 실행
# src/FINAL_LGBM.ipynb 를 순서대로 실행
# 데이터 경로: src/data/ 기준
```

**노트북 실행 순서**

| 섹션 | 내용 |
|------|------|
| 1. 데이터 로딩 | train / test 로드 및 스키마 검증 |
| 2. 기본 전처리 | 날짜 파싱, 결측 처리 |
| 3. 외부 데이터 | 날씨 데이터 병합 |
| 4. 피처 엔지니어링 | 날짜 / 메뉴 / 업장 / 날씨 / 시계열 피처 생성 |
| 5. 학습 데이터 구성 | Time-based split (validation: 최근 28일) |
| 6. 모델 학습 | Hurdle Model (Classifier + Regressor) |
| 7. Weather OFF 모델 | 날씨 미포함 백업 모델 학습 |
| 8. 전역 규칙 | 메뉴 gate map, 업장 성수기 맵 생성 |
| 9. 성수기 반영 재학습 | 성수기 피처 추가 후 재학습 |
| 10. 검증 | SMAPE 평가 및 파라미터 튜닝 |
| 11. 추론 | 재귀 7일 예측 + 제출 파일 생성 |

---

## 주요 의존성

```
lightgbm
pandas
numpy
scikit-learn
holidays
pathlib
```

---

## 결과

- 단일 회귀 모델 대비 Hurdle 구조가 실제 매출 분포에 더 근접한 예측 분산 확보
  - 단일 회귀 예측 표준편차: 15.94 → Hurdle 모델: 18.41 (실제: 58.64)
- Zero-Inflated 특성을 구조적으로 분리함으로써 매출 발생 여부 예측 안정성 향상
- Soft Gating을 통해 분류 경계 근방에서의 예측값 불연속 문제 완화
