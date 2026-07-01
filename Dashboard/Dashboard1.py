
# 실행방법
# 아나콘다 프롬포트 실행
# cd /d "파이썬 파일 저장된 폴더 경로"
# pip install streamlit
# streamlit run Dashboard1.py
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

st.set_page_config(layout="wide", page_title="Die Casting Process Dashboard")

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
PRODUCT_TYPE_ORDER = ["Product type 1","Product type 2"]  # "전체" 제거
PRODUCT_TYPE_MAP = {"Product type 1":1,"Product type 2":2}  # "전체" 제거
product_type_label = st.sidebar.selectbox("제품 유형", options=PRODUCT_TYPE_ORDER, index=0)  # 기본값: Product type 1
selected_product_type = PRODUCT_TYPE_MAP[product_type_label]

DEFECT_COLS = [col for col in df.columns if col.startswith("Defects__")]
selected_defects = st.sidebar.multiselect("불량 유형 (복수 선택 가능)", options=DEFECT_COLS)

# SHOT NO 슬라이더
# min_shot = int(df[df["Process__Product_Type"] == selected_product_type].index.min())
# max_shot = int(df[df["Process__Product_Type"] == selected_product_type].index.max())
# selected_shot = st.sidebar.slider("SHOT NO 선택", min_value=min_shot, max_value=max_shot, value=max_shot, key="shot_slider")

# ----------------------------
# Product Type별 데이터 필터
type_df = df[df["Process__Product_Type"] == selected_product_type]

# 실제 SHOT index의 최소값과 전체 길이
shot_offset = int(type_df.index.min())   # 예: 4160
shot_length = len(type_df) - 1           # 슬라이더는 0 ~ N 표시

# 0부터 시작하는 슬라이더
selected_shot_display = st.sidebar.slider(
    "SHOT NO 선택",
    min_value=0,
    max_value=shot_length,
    value=shot_length,
    key="shot_slider"
)

# 슬라이더 값 -> 실제 index 변환
selected_shot_real = shot_offset + selected_shot_display

# 필터링
filtered_df = type_df[type_df.index <= selected_shot_real].copy()

# 참고용: 실제 SHOT NO 보여주기
st.sidebar.caption(f"실제 SHOT NO: {selected_shot_real:,}")
# ----------------------------

# 필터링된 데이터 생성
filtered_df = df[df.index <= selected_shot_real].copy()
filtered_df = filtered_df[filtered_df["Process__Product_Type"] == selected_product_type]
if selected_defects:
    defect_mask = filtered_df[selected_defects].sum(axis=1) > 0
    filtered_df = filtered_df[defect_mask | (filtered_df["Defect_YN"] == 0)]

# Dashboard 제목
st.markdown("<h2 style='text-align:center; margin-bottom:20px;'>Die Casting Process Dashboard</h2>", unsafe_allow_html=True)

# KPI 영역
# 총 불량률 (전체 제품 유형 기준, 전체 데이터 기준)
defect_rate_total = (df['Defect_YN'] == 1).mean() * 100  # 전체 df 기준

# 선택 제품 유형 기준 불량률
defect_rate_type_df = filtered_df[filtered_df["Process__Product_Type"] == selected_product_type]
defect_rate_type = (defect_rate_type_df['Defect_YN']==1).mean()*100
type_label = f"{product_type_label} 불량률 (%)"

st.markdown(
    f"""
    <div style="display:flex; justify-content:space-around; margin-bottom:10px;">
        <div style="border:1px solid #969696; padding:15px; text-align:center; width:22%;">
            <div style="font-size:14px;">총 SHOT</div>
            <div style="font-size:26px; font-weight:900;">{len(filtered_df):,}</div>
        </div>
        <div style="border:1px solid #969696; padding:15px; text-align:center; width:22%;">
            <div style="font-size:14px;">현재 SHOT NO</div>
            <div style="font-size:26px; font-weight:900;">{filtered_df.index.max():,}</div>
        </div>
        <div style="border:1px solid #969696; padding:15px; text-align:center; width:22%;">
            <div style="font-size:14px;">총 불량률 (%)</div>
            <div style="font-size:26px; font-weight:900;">
                {get_traffic_light(defect_rate_total)} {defect_rate_total:.2f} %
            </div>
        </div>
        <div style="border:1px solid #969696; padding:15px; text-align:center; width:22%;">
            <div style="font-size:14px;">{type_label}</div>
            <div style="font-size:26px; font-weight:900;">
                {get_traffic_light(defect_rate_type)} {defect_rate_type:.2f} %
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True
)
st.markdown("---")

# 한 줄에 3개 배치: 파이차트, 막대그래프, 생산 계획당 누적불량률
col_pie, col_bar, col_cumsum = st.columns([1,1,1])

def calc_figsize(col_ratio, width_base=6, height_base=3):
    return (width_base*col_ratio, height_base)

# 파이차트
with col_pie:
    st.markdown("<div style='font-size:16px; font-weight:bold'>불량률 분포</div>", unsafe_allow_html=True)
    pie_df = filtered_df["Defect_YN"].value_counts().rename({0:"양품",1:"불량"})
    explode_vals = [0.03]*len(pie_df)
    pie_colors = ["#26427C", "#7D9F93"][:len(pie_df)]  # 연한 초록 톤 다운
    fig, ax = plt.subplots(figsize=calc_figsize(1,height_base=3.5))
    ax.pie(pie_df, labels=pie_df.index, autopct="%1.1f%%", startangle=90,
           colors=pie_colors, explode=explode_vals)
    ax.axis("equal")
    plt.tight_layout(pad=0.1)
    st.pyplot(fig)

# 전체 불량 빈도 TOP5
with col_bar:
    st.markdown("<div style='font-size:16px; font-weight:bold'>전체 불량 빈도 TOP 5</div>", unsafe_allow_html=True)
    target_defects = selected_defects if selected_defects else DEFECT_COLS
    defect_df2 = filtered_df[filtered_df["Defect_YN"]==1]
    if len(defect_df2)==0:
        st.info("불량 데이터가 없습니다.")
    else:
        defect_sum = defect_df2[target_defects].sum().sort_values(ascending=False)
        defect_sum = defect_sum[defect_sum>0].head(5)
        if len(defect_sum)==0:
            st.info("선택한 불량 유형에 대한 발생 데이터가 없습니다.")
        else:
            n = len(defect_sum)
            if n == 1:
                colors = [(0.15,0.2,0.5)]
            else:
                start_rgb = np.array([38,66,124])/255
                end_rgb = np.array([160,214,160])/255  # 연한 초록 톤 다운
                colors = [tuple(start_rgb + (end_rgb - start_rgb)*(i/(n-1))) for i in range(n)]
            fig, ax = plt.subplots(figsize=calc_figsize(1,height_base=3.8))
            sns.barplot(x=defect_sum.values, y=defect_sum.index, palette=colors, ax=ax, orient='h')
            ax.set_xlabel("불량 수")
            ax.set_ylabel("")

            max_val = defect_sum.values.max()
            ax.set_xlim(0, max_val * 1.15)
            
            for p in ax.patches:
                width = p.get_width()
                ax.text(
                    width + max_val * 0.02,
                    p.get_y() + p.get_height() / 2,
                    f"{int(width):,}",
                    va="center",
                    ha="left",
                    fontsize=8,
                    color="black"
                )
            plt.tight_layout(pad=0.1)
            st.pyplot(fig)

# 생산 계획당 누적불량률
with col_cumsum:
    st.markdown("<div style='font-size:16px; font-weight:bold'>생산계획(Cycle)당 누적불량률</div>", unsafe_allow_html=True)
    temp_df = filtered_df.copy()
    temp_df['cycle'] = (temp_df['Process__Shot'] < temp_df['Process__Shot'].shift(1)).cumsum()
    temp_df['Defect_cumsum'] = temp_df.groupby('cycle')['Defect_YN'].cumsum()
    temp_df1 = temp_df.groupby('cycle').agg(
        cycle_count=('Defect_cumsum','size'),
        누적불량=('Defect_cumsum','max')
    ).reset_index()
    temp_df1['cycle당 누적불량률'] = round(temp_df1['누적불량']/temp_df1['cycle_count'],2)
    temp_df1['cycle'] = range(1, len(temp_df1)+1)
    n = len(temp_df1)
    if n == 1:
        colors = [(0.15,0.2,0.5)]
    else:
        start_rgb = np.array([38,66,124])/255
        end_rgb = np.array([160,214,160])/255
        colors = [tuple(start_rgb + (end_rgb - start_rgb)*(i/(n-1))) for i in range(n)]
    fig, ax = plt.subplots(figsize=(16,10))
    sns.barplot(x='cycle', y='cycle당 누적불량률', data=temp_df1, palette=colors, ax=ax)
    ax.set_xlabel("Cycle", fontsize=30)
    ax.set_ylabel("Cycle 당 누적불량률", fontsize=30)
    ax.tick_params(axis='x', labelsize=24)
    ax.tick_params(axis='y', labelsize=24)

    for p in ax.patches:
        height = p.get_height()
        ax.text(
            p.get_x() + p.get_width() / 2,
            height,
            f"{height:.2f}",
            ha="center",
            va="bottom",
            fontsize=22
        )

    plt.tight_layout(pad=0.1)
    st.pyplot(fig)

# 공정/센서 변수 리스트
process_feature = [f for f in FEATURES if f.startswith("Process__")]
sensor_feature = [f for f in FEATURES if f.startswith("Sensor__")]

st.markdown("<style> div[data-baseweb='select'] {width: 300px !important;} </style>", unsafe_allow_html=True)

# 공정/센서 변수 라인플롯
c1, c2 = st.columns([1,1])

with c1:
    select_p_feature = st.selectbox('공정변수 선택', process_feature, index=0)
    st.markdown(f"<div style='font-size:16px; font-weight:bold'>{select_p_feature}</div>", unsafe_allow_html=True)
    plot_df = filtered_df[[select_p_feature, "Process__Product_Type"]].reset_index(drop=True)
    plot_df["shot_order"] = plot_df.index
    fig, ax = plt.subplots(figsize=(20,8))
    sns.lineplot(data=plot_df, x='shot_order', y=select_p_feature, hue="Process__Product_Type",
                 palette={1: (0.15,0.2,0.5), 2: (125/255,159/255,147/255)}, ax=ax)
    ax.set_xlabel("SHOT")
    ax.set_ylabel(select_p_feature)
    plt.tight_layout(pad=0.1)
    st.pyplot(fig)

with c2:
    select_s_feature = st.selectbox('센서변수 선택', sensor_feature, index=0)
    st.markdown(f"<div style='font-size:16px; font-weight:bold'>{select_s_feature}</div>", unsafe_allow_html=True)
    plot_df = filtered_df[[select_s_feature, "Process__Product_Type"]].reset_index(drop=True)
    plot_df["shot_order"] = plot_df.index
    fig, ax = plt.subplots(figsize=(20,8))
    sns.lineplot(data=plot_df, x='shot_order', y=select_s_feature, hue="Process__Product_Type",
                 palette={1: (0.15,0.2,0.5), 2: (125/255,159/255,147/255)}, ax=ax)
    ax.set_xlabel("SHOT")
    ax.set_ylabel(select_s_feature)
    plt.tight_layout(pad=0.1)
    st.pyplot(fig)
