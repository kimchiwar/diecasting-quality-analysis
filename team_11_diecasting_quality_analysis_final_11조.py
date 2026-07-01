
#===========================================================
# 1. 데이터 준비
#===========================================================

# 1-1. 라이브러리 불러오기
# 데이터 분석 기본 라이브러리
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

# StandardScaler 라이브러리
from sklearn.preprocessing import StandardScaler

# 머신러닝 관련 라이브러리
from sklearn.model_selection import train_test_split, cross_val_predict, GridSearchCV
from sklearn.multioutput import MultiOutputClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score, roc_auc_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import joblib

# pandas 옵션
pd.set_option("display.max_columns", 200)
pd.set_option("display.width", 200)

# 1-2. 한글 깨짐 방지
plt.rcParams['font.family'] = 'Malgun Gothic'

# 1-3. 마이너스 깨짐 방지
plt.rcParams['axes.unicode_minus'] = False


#===========================================================
# 2. 데이터 불러오기
#===========================================================

# 2-1. 전처리 진행할 데이터 경로
path = "./data/DieCasting_Quality_Raw_Data.csv"

# 2-2. 멀티 헤더로 CSV 로드 (1행: 대분류, 2행: 소분류)
df = pd.read_csv(path, header=[0, 1])

# 2-3. 멀티 인덱스 컬럼 -> 단일 문자열 컬럼으로 변환
df.columns = [
    f"{str(a).strip()}__{str(b).strip()}"
    for a, b in df.columns
]


#===========================================================
# 3. 기본 전처리
#===========================================================

# 3-1. 결측치 제거
print("Before dropna:", df.shape)
df = df.dropna(axis=0, how="any")
print("After dropna :", df.shape)

# 3-2. 불량 컬럼 2진수 처리 (값 2 또는 3 -> 1)
defect_cols = [c for c in df.columns if c.startswith("Defects__")]
df[defect_cols] = df[defect_cols].apply(lambda x: x.where(x==0, 1))

# 3-3. 불량 CAVITY 1,2 합치기
base_names = set(c.rsplit("_", 1)[0] for c in defect_cols)
for base in base_names:
    cols = [c for c in defect_cols if c.startswith(base + "_")]
    df[base] = df[cols].max(axis=1)

# 기존 _1, _2 컬럼 삭제
df.drop(columns=defect_cols, inplace=True)

# 3-4. 13개 불량 컬럼 -> 4개 Risk 항목 분류
risk_map = {
    "Risk_Fill": ["Short_Shot", "Cold_Flow", "Misrun"],
    "Risk_Cooling": ["Shrinkage", "Porosity", "Blow_Hole"],
    "Risk_Mechanical": ["Crack", "Deformation", "Breakage"],
    "Risk_Environment": ["Oxide", "Inclusion", "Stain", "Discoloration"]
}

for risk, defect_list in risk_map.items():
    cols = [c for c in df.columns if any(d in c for d in defect_list)]
    df[risk] = df[cols].sum(axis=1)

# 불량 여부 단일 라벨 생성
df["Defect_YN"] = df[[*risk_map.keys()]].sum(axis=1).clip(upper=1)


#===========================================================
# 4. 이상치 제거 (이상치 판별 기준 : Quantile Q0.001 ~ Q0.999)
#===========================================================

df_clean = df.copy()
remove_log = []

# 4-1. 물리적으로 불가능한 값 제거 (0 이상만) -- 음수값 제거
physical_mask = pd.Series(False, index=df_clean.index)
process_cols = [
    "Process__Velocity_1","Process__Velocity_2","Process__Velocity_3",
    "Process__High_Velocity","Process__Cylinder_Pressure",
    "Process__Rapid_Rise_Time","Process__Biscuit_Thickness",
    "Process__Clamping_Force","Process__Cycle_Time",
    "Process__Pressure_Rise_Time","Process__Casting_Pressure",
    "Process__Spray_Time","Process__Spray_1_Time","Process__Spray_2_Time"
]
sensor_cols = [
    "Sensor__Melting_Furnace_Temp","Sensor__Air_Pressure",
    "Sensor__Coolant_Temp","Sensor__Coolant_Pressure",
    "Sensor__Factory_Temp","Sensor__Factory_Humidity"
]
for col in process_cols + sensor_cols:
    physical_mask |= (pd.to_numeric(df_clean[col], errors="coerce") <= 0)

remove_log.append(("physical<=0", int(physical_mask.sum())))
df_clean = df_clean.loc[~physical_mask].copy()

# 4-2. 상식적인 오류값 제거
hard_mask = pd.Series(False, index=df_clean.index)

# 습도는 0-100% 사이
if "Sensor__Factory_Humidity" in df_clean.columns:
    hard_mask |= (df_clean["Sensor__Factory_Humidity"] < 0) | (df_clean["Sensor__Factory_Humidity"] > 100)

# 공장 온도는 섭씨 영하 20도에서 80도 사이
if "Sensor__Factory_Temp" in df_clean.columns:
    hard_mask |= (df_clean["Sensor__Factory_Temp"] < -20) | (df_clean["Sensor__Factory_Temp"] > 80)

n_rm = int(hard_mask.sum())
remove_log.append(("hard_bounds(factory)", n_rm))
df_clean = df_clean.loc[~hard_mask].copy()

# 4-3. Quantile 기준 이상치 제거 (제품별)
upper_q = 0.999
lower_q = 0.001

ultra_mask = pd.Series(False, index=df_clean.index)
cols_for_ultra = process_cols + sensor_cols

for col in cols_for_ultra:
    for pt in df_clean["Process__Product_Type"].unique():
        pt_mask = df_clean["Process__Product_Type"] == pt
        x = pd.to_numeric(df_clean.loc[pt_mask, col], errors="coerce").dropna()
        if x.empty:
            continue
        upper_thr = x.quantile(upper_q)
        lower_thr = x.quantile(lower_q)
        ultra_mask |= (
            ((pd.to_numeric(df_clean[col], errors="coerce") > upper_thr) |
             (pd.to_numeric(df_clean[col], errors="coerce") < lower_thr))
            & pt_mask
        )

# 실제 제거 수 계산
n_ultra = int(ultra_mask.sum())
remove_log.append((f"ultra<{lower_q:.3f} or >{upper_q:.3f}_by_product", n_ultra))
df_clean = df_clean.loc[~ultra_mask].copy()

# 4-4. 제거 요약
# 각 방식을 적용했을 때 몇 개가 제거되고, 몇 개가 남는지 결과 출력
print("=== Outlier removal summary (Quantile) ===")
print("Original:", df.shape)
print("Cleaned :", df_clean.shape)
print("Removed :", df.shape[0] - df_clean.shape[0])
print(pd.DataFrame(remove_log, columns=["rule", "removed_rows"]))


#===========================================================
# 5. 머신러닝용 추가 전처리
#===========================================================

df_train = df_clean.reset_index(drop=True).copy()

# 5-1. Product Type 이진화
df_train["Process__Product_Type"] = df_train["Process__Product_Type"].replace({1:0, 2:1})

# 5-2. 독립변수 표준화
feature_names=['Process__Product_Type', 'Process__Velocity_1', 'Process__Velocity_2', 'Process__Velocity_3',
               'Process__High_Velocity', 'Process__Cylinder_Pressure', 'Process__Rapid_Rise_Time',
               'Process__Biscuit_Thickness', 'Process__Clamping_Force', 'Process__Cycle_Time',
               'Process__Pressure_Rise_Time', 'Process__Casting_Pressure', 'Process__Spray_Time',
               'Process__Spray_1_Time', 'Process__Spray_2_Time', 'Sensor__Melting_Furnace_Temp',
               'Sensor__Air_Pressure', 'Sensor__Coolant_Temp', 'Sensor__Coolant_Pressure',
               'Sensor__Factory_Temp', 'Sensor__Factory_Humidity']

# 지정된 컬럼으로 임시 dataframe 생성
base_df = pd.DataFrame(df_train, columns=feature_names)
scale_df = StandardScaler().fit_transform(base_df)

# 표준화 완료된 데이터 프레임
scale_df = pd.DataFrame(data=scale_df, columns=feature_names)
scale_df['Process__Product_Type'] = df_train['Process__Product_Type']

# 컬럼 순서 재정의
cols = ['Process__Product_Type'] + [c for c in scale_df.columns if c != 'Process__Product_Type']
scale_df = scale_df[cols]
scale_df = pd.DataFrame(data=scale_df, columns=feature_names)

# 5-3. 리스크 이진화
risk_cols = ["Risk_Fill", "Risk_Cooling", "Risk_Mechanical", "Risk_Environment"]
scale_df["Defect_YN"] = df_train["Defect_YN"]
scale_df[risk_cols] = df_train[risk_cols]

X = df_train[feature_names]
y = df_train[risk_cols]
y = (y>0).astype(int)


#===========================================================
# 6. 전처리 완료 후 EDA 분석
#===========================================================

# Product Type별 불량 발생률 시각화
df_def = df_clean.copy()
defect_rate_by_product = (
    df_def.groupby("Process__Product_Type")[list(risk_map.keys())]
    .mean().T
)
defect_rate_by_product["diff_(2-1)"] = (
    defect_rate_by_product[2] - defect_rate_by_product[1]
)
defect_rate_by_product["abs_diff"] = defect_rate_by_product["diff_(2-1)"].abs()
defect_rate_by_product_sorted = defect_rate_by_product.sort_values(
    "abs_diff", ascending=False
)
top_risks = defect_rate_by_product_sorted.head(4).index
defect_rate_by_product.loc[top_risks, [1, 2]].plot(
    kind="bar", figsize=(10, 5)
)
plt.title("Top Risk Rate Differences by Product Type")
plt.ylabel("Defect Rate")
plt.xlabel("Risk Type")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()


# 6-1. Shot 기준 누적 불량률 시각화
temp_df = df_clean.copy()

# 'Process__Shot' 값이 이전 행보다 작아지면 새로운 그룹
# -> 같은 Shot 그룹끼리 묶기
temp_df['cycle'] = (temp_df['Process__Shot'] < temp_df['Process__Shot'].shift(1)).cumsum()

# 각 그룹별 누적 불량 계산
temp_df['Defect_cumsum'] = temp_df.groupby('cycle')['Defect_YN'].cumsum()

# 그룹별 통계: 사이즈, 누적 불량
temp_df1 = temp_df.groupby('cycle').agg(
    cycle_count=('Defect_cumsum', 'size'),
    누적불량=('Defect_cumsum', 'max')
).reset_index()

# 그룹별 누적 불량률 계산
temp_df1['cycle당 누적 불량률'] = round(temp_df1['누적불량'] / temp_df1['cycle_count'], 2)

# 누적 불량률 시각화
plt.figure(figsize=(10,5))
sns.barplot(data=temp_df1, x='cycle', y='cycle당 누적 불량률')
plt.title("Shot 기준 cycle당 누적 불량률")
plt.xlabel("Cycle")
plt.ylabel("누적 불량률")
plt.tight_layout()
plt.show()


#===========================================================
# 7. CSV 저장 (최종 전처리된 결과물)
#===========================================================

df_clean.to_csv("./preprocessed_df_clean.csv", index=False)
scale_df.to_csv("./preprocessed_df_for_train.csv", index=False)


#===========================================================
# 8. 모델 학습용 데이터 정의 (Risk 4개)
#===========================================================

X = scale_df[feature_names]
y = scale_df[risk_cols]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2,
    stratify=y.sum(axis=1), # 멀티라벨 전체 조합까지 고려 못해도 정상/불량별 분포 비율이라도 동일하게
    random_state=42
)


#===========================================================
# 9. 모델 학습 진행 평가 (RandomForest, XGBoost, LGBM)
#===========================================================

# 모델 래핑
models = {
    "RandomForest": RandomForestClassifier(random_state=42),
    "XGBoost": XGBClassifier(random_state=42, eval_metric='logloss', objective='binary:logistic'),
    "LGBM": LGBMClassifier(random_state=42)
}

# 멀티라벨용 래핑
multi_models = {name: MultiOutputClassifier(model) for name, model in models.items()}
results = {}

# 관측
for name, model in multi_models.items():
    # 각 라벨별 predict_proba (predict_proba : 확률 반환)
    y_proba = cross_val_predict(model, X_train, y_train, cv=5, method='predict_proba', n_jobs=-1)

    # y_pred 결정 (threshold 0.5)
    y_pred = np.array([(y[:,1] > 0.5).astype(int) for y in y_proba]).T
    y_true = y_train.values

    # f1_macro, precision_macro, recall_macro
    results[name] = {
        "precision": round(precision_score(y_true, y_pred, average='weighted'), 2),
        "recall": round(recall_score(y_true, y_pred, average='weighted'), 2),
        "f1-score": round(f1_score(y_true, y_pred, average='weighted'), 2),
        "roc_auc": round(np.mean([roc_auc_score(y_true[:,i], y_proba[i][:,1]) for i in range(y_true.shape[1])]), 2)
    }

# f1-score와 roc_auc 점수를 비교한 결과 RandomForest의 예측성능이 가장 높다 판단되어 해당 모델로 선정
pd.DataFrame(results).T


#===========================================================
# 10. 최적 모델 하이퍼파라미터 선정 (RandomForest) - 멀티라벨 분류
#===========================================================

rf_clf = RandomForestClassifier(random_state=42)
multi_rf = MultiOutputClassifier(rf_clf, n_jobs=-1)

# 하이퍼파라미터 그리드 정의
param_grid_rf = {
    'estimator__n_estimators': [100, 200, 300, 400],
    'estimator__max_depth': [None, 10, 20, 30],
    'estimator__min_samples_split': [2, 5, 10],
    'estimator__min_samples_leaf': [1, 2, 4]
}

# 최적 하이퍼파라미터 탐색
grid_rf = GridSearchCV(
    estimator=multi_rf,
    param_grid=param_grid_rf,
    scoring='f1_weighted', # GridSearchCV에는 멀티라벨용 roc_auc 지원 안함
    cv=5,
    n_jobs=-1,
    verbose=1
)

# 학습
grid_rf.fit(X_train, y_train)
print("최적 하이퍼파라미터:", grid_rf.best_params_)
print("최적 CV f1-weighted:", round(grid_rf.best_score_, 2))


#===========================================================
# 11. 최적 하이퍼파라미터 적용 후 성능 평가
#===========================================================

rf_clf_best = RandomForestClassifier(
    max_depth=grid_rf.best_params_['estimator__max_depth'],
    n_estimators=grid_rf.best_params_['estimator__n_estimators'],
    min_samples_split=grid_rf.best_params_['estimator__min_samples_split'],
    min_samples_leaf=grid_rf.best_params_['estimator__min_samples_leaf'],
    random_state=42,
    n_jobs=-1
)

multi_rf_best = MultiOutputClassifier(rf_clf_best)
tunning_results = {}

# 예측 확률 확인
y_proba = cross_val_predict(
        multi_rf_best,
        X_train,
        y_train,
        cv=5,
        method='predict_proba',  # 확률 반환
        n_jobs=-1
    )

# y_pred 결정 (threshold 0.5)
y_pred = np.array([(y[:,1] > 0.5).astype(int) for y in y_proba]).T
y_true = y_train.values

# f1_macro, precision_macro, recall_macro
tunning_results = {
    "precision": round(precision_score(y_true, y_pred, average='weighted'), 2),
    "recall": round(recall_score(y_true, y_pred, average='weighted'), 2),
    "f1-score": round(f1_score(y_true, y_pred, average='weighted'), 2),
    "roc_auc": round(np.mean([roc_auc_score(y_true[:,i], y_proba[i][:,1]) for i in range(y_true.shape[1])]), 2)
}

# 하이퍼파라미터 적용 전과 비교
merged = {}
for k in tunning_results.keys():
    merged[k] = {
        'before': results['RandomForest'][k],
        'after': tunning_results[k]
    }

pd.DataFrame(merged)


#===========================================================
# 12. 최종 모델 학습 및 테스트 데이터 예측
#===========================================================

multi_rf_best.fit(X_train, y_train)   # 최종 모델 학습

# 테스트 데이터 예측
y_pred_rf = multi_rf_best.predict(X_test)

# f1-score 확인
f1_test = f1_score(y_test, y_pred_rf, average='weighted')
print("Test f1-score:", round(f1_test, 2))


#===========================================================
# 13. 모델 저장 및 불러오기
#===========================================================

# 학습한 멀티라벨 모델 저장
joblib.dump(multi_rf_best, "multi_rf_best.pkl")

# 저장한 모델 불러오기
multi_rf_best_loaded = joblib.load("multi_rf_best.pkl")

# 테스트 데이터 재예측
y_pred_rf = multi_rf_best_loaded.predict(X_test)
proba = multi_rf_best_loaded.predict_proba(X_test)

# 각 라벨별 예측 확률 추출
proba_dict = {
    "Risk_Fill": proba[0][:, 1],
    "Risk_Cooling": proba[1][:, 1],
    "Risk_Mechanical": proba[2][:, 1],
    "Risk_Environment": proba[3][:, 1],
}

# 각 라벨별 ROC-AUC 계산
roc_auc_list = [roc_auc_score(y_test[col], proba_dict[col]) for col in y_test.columns]

# 라벨별 ROC-AUC 출력
for label, auc in zip(y_test.columns, roc_auc_list):
    print(f"{label} ROC-AUC: {auc:.2f}")

# 멀티라벨 macro ROC-AUC 평균
roc_auc_mean = np.mean(roc_auc_list)
print(f"\nROC-AUC (평균): {roc_auc_mean:.2f}")

# Classification Report 출력
print(classification_report(y_test, y_pred_rf))


#===========================================================
# 14. 이진분류 모델 학습/평가/저장 (Defect_YN)
#===========================================================

# 14-1. 학습용 데이터 정의
X_bin = scale_df[feature_names]
y_bin = scale_df["Defect_YN"]

# 14-2. 모델 정의
X_train_bin, X_test_bin, y_train_bin, y_test_bin = train_test_split(
    X_bin, y_bin, test_size=0.2, stratify=y_bin, random_state=42
)

models_bin = {
    "RandomForest": RandomForestClassifier(random_state=42),
    "XGBoost": XGBClassifier(random_state=42, eval_metric='logloss', objective='binary:logistic'),
    "LGBM": LGBMClassifier(random_state=42)
}

results_bin = {}

# 14-3. Cross-validation 평가
for name, model in models_bin.items():
    y_proba = cross_val_predict(model, X_train_bin, y_train_bin, cv=5, method='predict_proba', n_jobs=-1)
    y_pred = (y_proba[:,1] > 0.5).astype(int)
    results_bin[name] = {
        "precision": round(precision_score(y_train_bin, y_pred), 2),
        "recall": round(recall_score(y_train_bin, y_pred), 2),
        "f1-score": round(f1_score(y_train_bin, y_pred), 2),
        "roc_auc": round(roc_auc_score(y_train_bin, y_proba[:,1]), 2)
    }

pd.DataFrame(results_bin)

# 14-4. 최종 RandomForest 모델 학습
rf_bin = RandomForestClassifier(random_state=42)
rf_bin.fit(X_train_bin, y_train_bin)

# 테스트 데이터 예측
y_pred_bin = rf_bin.predict(X_test_bin)
y_proba_bin = rf_bin.predict_proba(X_test_bin)[:,1]

# 평가
print("=== Defect_YN Binary Classification ===")
print(classification_report(y_test_bin, y_pred_bin))
roc_auc_bin = roc_auc_score(y_test_bin, y_proba_bin)
print("ROC-AUC:", round(roc_auc_bin, 2))

# 15-5. 모델 저장
joblib.dump(rf_bin, "rf_bin_defect_yn.pkl")
