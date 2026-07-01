# 실행방법
# 아나콘다 프롬포트 실행
# cd /d "파이썬 파일 저장된 폴더 경로"
# pip install streamlit
# streamlit run streamlit_03.py
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from io import BytesIO

st.set_page_config(layout="wide", page_title="Die Casting Process Predict Dashboard")

plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

# ----------------------------
# 신호등 함수 정의 (KPI에서 사용)
def get_traffic_light(value):
    if value < 10:
        return "🟢"
    elif value < 20:
        return "🟡"
    else:
        return "🔴"
# ----------------------------

# 데이터 로드
df = pd.read_csv("./df_clean.csv")
predict_result_df = pd.read_csv("./predict_result.csv", index_col=0)

FEATURES = [
    'Process__Velocity_1','Process__Velocity_2','Process__Velocity_3',
    'Process__High_Velocity','Process__Cylinder_Pressure',
    'Process__Rapid_Rise_Time','Process__Biscuit_Thickness',
    'Process__Clamping_Force','Process__Cycle_Time',
    'Process__Pressure_Rise_Time','Process__Casting_Pressure',
    'Process__Spray_Time','Process__Spray_1_Time','Process__Spray_2_Time',
    'Sensor__Melting_Furnace_Temp','Sensor__Air_Pressure',
    'Sensor__Coolant_Temp','Sensor__Coolant_Pressure',
    'Sensor__Factory_Temp','Sensor__Factory_Humidity'
]

# Sidebar 필터
st.sidebar.header("필터")
PRODUCT_TYPE_MAP = {"Product type 1": 1,"Product type 2": 2}
product_type_label = st.sidebar.selectbox("제품 유형", options=list(PRODUCT_TYPE_MAP.keys()), index=0)
selected_product_type = PRODUCT_TYPE_MAP[product_type_label]

# 필터링된 데이터 생성
filtered_df = df.copy()
filtered_df2 = predict_result_df.copy()
if selected_product_type != "ALL":
    filtered_df = filtered_df[filtered_df["Process__Product_Type"] == selected_product_type]
    filtered_df2 = predict_result_df[predict_result_df["Process__Product_Type"] == selected_product_type]

# Dashboard 제목
st.markdown(
    """
    <h2 style='text-align:center; margin-bottom:20px;'>Die Casting Process Predict Dashboard</h2>
    """, unsafe_allow_html=True
)

# KPI 영역
defect_rate = (predict_result_df['predict']==1).mean()*100
defect_rate1 = (filtered_df2['predict']==1).mean()*100
st.markdown(
    f"""
    <div style="display:flex; justify-content:space-around; margin-bottom:10px;">
        <div style="border:1px solid #969696; padding:15px; text-align:center; width:22%;">
            <div style="font-size:14px;">총 SHOT</div>
            <div style="font-size:26px; font-weight:900;">{len(predict_result_df):,}</div>
        </div>
        <div style="border:1px solid #969696; padding:15px; text-align:center; width:22%;">
            <div style="font-size:14px;">현재 SHOT NO</div>
            <div style="font-size:26px; font-weight:900;">{predict_result_df.index.max():,}</div>
        </div>
        <div style="border:1px solid #969696; padding:15px; text-align:center; width:22%;">
            <div style="font-size:14px;">총 불량률 (%)</div>
            <div style="font-size:26px; font-weight:900;">{get_traffic_light(defect_rate)}{(predict_result_df['predict']==1).mean()*100:.2f} %</div>
        </div>
        <div style="border:1px solid #969696; padding:15px; text-align:center; width:22%;">
            <div style="font-size:14px;">{product_type_label} 불량률 (%)</div>
            <div style="font-size:26px; font-weight:900;">{get_traffic_light(defect_rate1)}{(filtered_df2['predict']==1).mean()*100:.2f} %</div>
        </div>
    </div>
    """, unsafe_allow_html=True
)
st.markdown("---")

def calc_figsize(col_ratio, width_base=6, height_base=3):
    return (width_base*col_ratio, height_base)

# Test data 기반 불량 예측 결과 (제품 유형 필터만 적용)
st.subheader("Test Data 기반 불량 예측 결과")
plot_df = predict_result_df.copy()
if selected_product_type != "ALL":
    plot_df = plot_df[plot_df["Process__Product_Type"] == selected_product_type]
plot_df = plot_df.reset_index(drop=True)
fig, ax = plt.subplots(figsize=(20,5))  # 세로 조금 늘림
sns.lineplot(data=plot_df, x=plot_df.index, y='predict', color='royalblue', ax=ax)
ax.set_xlabel("Shot", fontsize=12)
ax.set_ylabel("Predict", fontsize=12)
plt.tight_layout(pad=0.1)
st.pyplot(fig)

# 머신러닝 결과 분석
st.markdown("<div style='font-size:20px; font-weight:bold; margin-bottom:10px;'>🔍 불량 예측 결과 기반 주요 변수 분석</div>", unsafe_allow_html=True)
priority_rows=[]
filtered_df_ml = df.copy()
if selected_product_type != "ALL":
    filtered_df_ml = filtered_df_ml[filtered_df_ml["Process__Product_Type"] == selected_product_type]
for var in FEATURES:
    defect_median=predict_result_df[predict_result_df["predict"]==1][var].median()
    normal_median=filtered_df_ml[filtered_df_ml["Defect_YN"]==0][var].median()
    if pd.isna(defect_median) or pd.isna(normal_median): continue
    diff_pct=(defect_median-normal_median)/normal_median*100
    priority_rows.append({"Variable":var,"Median_Normal":normal_median,"Median_Defect":defect_median,
                          "Diff(%)":round(diff_pct,2),"Abs_Diff(%)":abs(round(diff_pct,2))})

priority_pred_df=pd.DataFrame(priority_rows).sort_values("Abs_Diff(%)",ascending=False).reset_index(drop=True)

col_left, col_space, col_right = st.columns([1.5,0.01,1.1])

# Check 필요 주요 변수 표 (DataFrame)
with col_left:
    st.markdown("<div style='font-size:16px; font-weight:bold'>Check 필요 주요 변수 (예측 기반)</div>", unsafe_allow_html=True)
    st.dataframe(priority_pred_df.drop(columns="Abs_Diff(%)")) # use_container_width=True

# 불량 변동 Top 변수 막대그래프
with col_right:
    st.markdown("<div style='font-size:16px; font-weight:bold'>불량 예측 기준 정상대비 변동률 TopN 변수</div>", unsafe_allow_html=True)
    top_n=st.selectbox("Top N 선택",[5,10],index=0)
    top_df=priority_pred_df.head(top_n)
    n=len(top_df)
    base_color=np.array([65,105,225])/255
    colors=[tuple(base_color*(0.5+0.5*i/(n-1))) for i in range(n)]
    fig, ax = plt.subplots(figsize=calc_figsize(1,height_base=4.5))
    sns.barplot(data=top_df,x="Variable",y="Abs_Diff(%)",palette=colors,ax=ax)
    ax.set_xlabel("")
    ax.set_ylabel("정상 대비 변동률(%)")
    ax.tick_params(axis="x", rotation=30)

    for p in ax.patches:
        height = p.get_height()
        ax.text(
            p.get_x() + p.get_width() / 2,   # 막대 중앙
            height + (top_df["Abs_Diff(%)"].max() * 0.001),  # 막대 위 여백
            f"{height:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9
        )

    plt.tight_layout(pad=0.1)
    st.pyplot(fig, use_container_width=True)

# 생산 데이터 표 + CSV 다운로드 버튼
st.markdown("<div style='font-size:16px; font-weight:bold'>생산 데이터</div>", unsafe_allow_html=True)
st.dataframe(filtered_df2, height=250)

csv_bytes = filtered_df2.to_csv(index=False).encode('utf-8')
st.download_button(
    label="생산 데이터 CSV 다운로드",
    data=csv_bytes,
    file_name="production_data.csv",
    mime="text/csv"
)