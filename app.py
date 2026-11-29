import os
import pickle
import streamlit as st
from Orange.data import Domain, Table

# ---------------------------------------------------------
# 1. 페이지 기본 설정
# ---------------------------------------------------------
st.set_page_config(
    page_title="서울 지하철 혼잡도 신호등",
    page_icon="🚇",
    layout="wide",
)

# 모델 내부 instances 테이블이 비어 있을 경우를 대비한 1·2호선 50개 역 기본 정보
DEFAULT_STATIONS = [
    # 1호선 (연번 1~10, 고유역번호 150~159)
    (1, "1호선", 150, "서울역(1)"), (2, "1호선", 151, "시청(1)"),
    (3, "1호선", 152, "종각"), (4, "1호선", 153, "종로3가(1)"),
    (5, "1호선", 154, "종로5가"), (6, "1호선", 155, "동대문(1)"),
    (7, "1호선", 156, "신설동(1)"), (8, "1호선", 157, "제기동"),
    (9, "1호선", 158, "청량리"), (10, "1호선", 159, "동묘앞(1)"),
    # 2호선 (연번 11~50, 고유역번호 201~240)
    (11, "2호선", 201, "시청(2)"), (12, "2호선", 202, "을지로입구"),
    (13, "2호선", 203, "을지로3가(2)"), (14, "2호선", 204, "을지로4가(2)"),
    (15, "2호선", 205, "동대문역사문화공원(2)"), (16, "2호선", 206, "신당(2)"),
    (17, "2호선", 207, "상왕십리"), (18, "2호선", 208, "왕십리(2)"),
    (19, "2호선", 209, "한양대"), (20, "2호선", 210, "뚝섬"),
    (21, "2호선", 211, "성수"), (22, "2호선", 212, "건대입구(2)"),
    (23, "2호선", 213, "구의"), (24, "2호선", 214, "강변"),
    (25, "2호선", 215, "잠실나루"), (26, "2호선", 216, "잠실(2)"),
    (27, "2호선", 217, "잠실새내"), (28, "2호선", 218, "종합운동장(2)"),
    (29, "2호선", 219, "삼성"), (30, "2호선", 220, "선릉"),
    (31, "2호선", 221, "역삼"), (32, "2호선", 222, "강남"),
    (33, "2호선", 223, "교대(2)"), (34, "2호선", 224, "서초"),
    (35, "2호선", 225, "방배"), (36, "2호선", 226, "사당(2)"),
    (37, "2호선", 227, "낙성대"), (38, "2호선", 228, "서울대입구"),
    (39, "2호선", 229, "봉천"), (40, "2호선", 230, "신림"),
    (41, "2호선", 231, "신대방"), (42, "2호선", 232, "구로디지털단지"),
    (43, "2호선", 233, "대림(2)"), (44, "2호선", 234, "신도림"),
    (45, "2호선", 235, "문래"), (46, "2호선", 236, "영등포구청(2)"),
    (47, "2호선", 237, "당산"), (48, "2호선", 238, "합정(2)"),
    (49, "2호선", 239, "홍대입구"), (50, "2호선", 240, "신촌"),
]

# 주요 환승역 목록 (환승 통로·엘리베이터 안내 분기용)
TRANSFER_STATIONS = {
    "서울역(1)", "시청(1)", "종로3가(1)", "동대문(1)", "신설동(1)", "청량리", "동묘앞(1)",
    "시청(2)", "을지로3가(2)", "을지로4가(2)", "동대문역사문화공원(2)", "신당(2)",
    "왕십리(2)", "성수", "건대입구(2)", "잠실(2)", "종합운동장(2)", "선릉",
    "강남", "교대(2)", "사당(2)", "대림(2)", "신도림", "영등포구청(2)", "당산",
    "합정(2)", "홍대입구",
}


# ---------------------------------------------------------
# 2. Orange3 모델 로드 및 역 카탈로그 추출
# ---------------------------------------------------------
@st.cache_resource
def load_model(model_bytes=None, model_path="subway_crowd_model.pkcls"):
    if model_bytes is not None:
        return pickle.loads(model_bytes)
    with open(model_path, "rb") as f:
        return pickle.load(f)


def get_station_catalog(model):
    """모델에 내장된 instances 테이블에서 역 메타데이터를 추출"""
    catalog = []
    inst = getattr(model, "instances", None)
    if inst is not None and len(inst) > 0:
        try:
            orig_domain = getattr(model, "original_domain", None)
            line_values = orig_domain["호선"].values if orig_domain else ["1호선", "2호선"]
            for i in range(len(inst)):
                row = inst[i]
                seq_no = int(row["연번"].value)
                line_idx = int(row["호선"].value)
                line_name = line_values[line_idx]
                station_code = int(row["고유역번호"].value)
                month_ts = float(row["수송연월"].value)
                station_name = str(row["역명"].value) if "역명" in inst.domain else f"역_{station_code}"
                catalog.append({
                    "연번": seq_no,
                    "호선": line_name,
                    "고유역번호": station_code,
                    "역명": station_name,
                    "수송연월": month_ts,
                })
            return catalog
        except Exception:
            pass

    # Fallback (학습 기준 시점 타임스탬프: 1735689600.0)
    for seq_no, line_name, station_code, station_name in DEFAULT_STATIONS:
        catalog.append({
            "연번": seq_no,
            "호선": line_name,
            "고유역번호": station_code,
            "역명": station_name,
            "수송연월": 1735689600.0,
        })
    return catalog


def predict_ridership(model, station):
    """Orange3 도메인 전처리(Normalizer/Indicator)를 유지하며 실시간 예측"""
    base_domain = getattr(model, "original_domain", None) or model.domain
    input_domain = Domain(base_domain.attributes)

    # 모델의 입력 변수 개수(5개)에 맞춰 값을 자동으로 채움
    row_dict = {
        "연번": float(station["연번"]),
        "호선": station["호선"],
        "고유역번호": float(station["고유역번호"]),
        "수송연월": float(station["수송연월"]),
    }
    input_row = [row_dict.get(attr.name, 0.0) for attr in input_domain.attributes]

    input_table = Table.from_list(input_domain, [input_row])
    pred = model(input_table)
    return max(0.0, float(pred[0]))

# ---------------------------------------------------------
# 3. 대형 신호등 시각화 컴포넌트
# ---------------------------------------------------------
def render_big_traffic_light(level_key, label_text, pill_color):
    is_red = level_key == "red"
    is_yellow = level_key == "yellow"
    is_green = level_key == "green"

    def lamp_css(active, active_color, dim_color, glow_rgba):
        if active:
            return (
                f"background: radial-gradient(circle at 35% 30%, #ffffff 0%, {active_color} 45%, {active_color} 100%);"
                f"box-shadow: 0 0 36px {glow_rgba}, 0 0 72px {glow_rgba};"
                f"border: 4px solid #ffffff;"
                f"transform: scale(1.06);"
                f"opacity: 1.0;"
            )
        return (
            f"background: {dim_color};"
            f"box-shadow: inset 0 6px 14px rgba(0, 0, 0, 0.7);"
            f"border: 3px solid #2c313a;"
            f"opacity: 0.25;"
        )

    red_style = lamp_css(is_red, "#ff3b30", "#4a1715", "rgba(255, 59, 48, 0.85)")
    yellow_style = lamp_css(is_yellow, "#ffcc00", "#4d3f10", "rgba(255, 204, 0, 0.85)")
    green_style = lamp_css(is_green, "#34c759", "#143d1f", "rgba(52, 199, 89, 0.85)")

    st.markdown(
        f"""
        <div style="display:flex; flex-direction:column; align-items:center; padding:10px 0;">
            <div style="
                background: linear-gradient(150deg, #22262e, #12151a);
                padding: 28px 36px;
                border-radius: 38px;
                border: 5px solid #3a404d;
                box-shadow: 0 20px 40px rgba(0, 0, 0, 0.35);
                display: flex;
                flex-direction: column;
                align-items: center;
                gap: 22px;
                width: 196px;
            ">
                <div style="width:114px; height:114px; border-radius:50%; display:flex; align-items:center; justify-content:center; font-size:22px; font-weight:800; color:#fff; transition:all 0.25s ease; {red_style}">
                    {"혼잡" if is_red else ""}
                </div>
                <div style="width:114px; height:114px; border-radius:50%; display:flex; align-items:center; justify-content:center; font-size:22px; font-weight:800; color:#1c1c1e; transition:all 0.25s ease; {yellow_style}">
                    {"보통" if is_yellow else ""}
                </div>
                <div style="width:114px; height:114px; border-radius:50%; display:flex; align-items:center; justify-content:center; font-size:22px; font-weight:800; color:#fff; transition:all 0.25s ease; {green_style}">
                    {"여유" if is_green else ""}
                </div>
            </div>
            <div style="
                margin-top: 18px;
                padding: 9px 26px;
                border-radius: 999px;
                background-color: {pill_color};
                color: #ffffff;
                font-size: 21px;
                font-weight: 800;
            ">
                {label_text}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------
# 4. 어르신·유모차 맞춤 여유 시간대 및 환승 팁
# ---------------------------------------------------------
def build_accessibility_tips(level_key, station_name, line_name):
    is_transfer = station_name in TRANSFER_STATIONS

    if level_key == "green":
        time_tip = (
            "**오전 10:00~11:30** 및 **오후 14:00~16:00** 사이가 가장 한산하며, "
            "출퇴근 시간(07:30~09:30, 17:30~19:30)을 제외하면 평일 낮 시간대 전반적으로 여유롭게 이동할 수 있습니다."
        )
        transfer_tip = (
            f"**{station_name}**은 환승역입니다. 일반 환승 계단 대신 승강장 내 **교통약자 전용 엘리베이터(무단차 동선)**를 따라 이동하시면 유모차·보행보조기 환승이 안전합니다."
            if is_transfer
            else f"**{station_name}**은 {line_name} 단독 정차역으로 환승 인파 교차가 적어 개찰구와 엘리베이터 동선이 비교적 단순합니다."
        )
        boarding_tip = "전동차 양 끝단(1-1, 10-4 등) 교통약자석 인근 칸을 이용하면 엘리베이터 탑승구와 가장 가깝습니다."

    elif level_key == "yellow":
        time_tip = (
            "혼잡이 시작되는 오전 9시 이전과 오후 5시 이후를 피해, "
            "**오전 10:30~11:30** 또는 **오후 14:00~15:30** 시간대 이용을 권장합니다."
        )
        transfer_tip = (
            f"**{station_name}** 환승 시 인파가 몰리는 중앙 에스컬레이터 대신 **승강장 양 끝쪽 엘리베이터**를 이용하시면 대기 줄과 끼임 위험을 줄일 수 있습니다."
            if is_transfer
            else f"**{station_name}** 하차 후 지상으로 이동할 때 완만한 경사로 및 엘리베이터 출구 번호를 승강장 안내도에서 먼저 확인하세요."
        )
        boarding_tip = "스크린도어 바닥의 **파란색 휠체어·유모차 전용 승차 위치**에서 대기하고, 열차 문이 완전히 열린 뒤 탑승하세요."

    else:  # red (혼잡)
        time_tip = (
            "월간 승하차 인원이 매우 많은 **초혼잡 구간**입니다. 어르신·유모차 동반 시 "
            "**오전 10:30~11:30, 오후 14:00~15:30 외 시간대는 가급적 회피**하시는 것이 안전합니다."
        )
        transfer_tip = (
            f"**{station_name}**은 환승 통로 병목이 심한 주요 환승 거점입니다. 일반 환승 통로 대신 **'또타지하철' 앱의 교통약자 엘리베이터 경로** 또는 역무원 호출 벨 안내를 꼭 받으세요."
            if is_transfer
            else f"**{station_name}**은 개찰구·출구 혼잡도가 매우 높습니다. 일반 회전식 개찰구 대신 **폭이 넓은 교통약자 전용 개찰구**를 이용하세요."
        )
        boarding_tip = "인파가 몰릴 때는 무리하게 탑승하지 말고 **한 열차 보내기**를 활용하시고, 유모차 바퀴 잠금장치를 반드시 고정하세요."

    return time_tip, transfer_tip, boarding_tip


# ---------------------------------------------------------
# 5. 메인 화면 UI
# ---------------------------------------------------------
st.title("🚇 서울 지하철 역별 예상 혼잡도 신호등")
st.caption("Orange3 신경망 모델(`subway_crowd_model.pkcls`) 기반 실시간 월간 승하차 예측 및 어르신·유모차 이동 가이드")

# 모델 로드 (기본 파일명 + 한글 파일명 자동 탐색 + 사이드바 수동 업로드 지원)
candidate_files = ["subway_crowd_model.pkcls", "지하철 역별 월별 승하차인원.pkcls"]
found_path = next((p for p in candidate_files if os.path.exists(p)), None)
model = None

with st.sidebar:
    st.header("⚙️ 모델 및 신호등 기준")
    if found_path:
        st.success(f"모델 연결됨: `{found_path}`")
        model = load_model(model_path=found_path)
    else:
        st.warning("폴더에서 `.pkcls` 모델 파일을 찾지 못했습니다. 아래에서 직접 업로드해주세요.")
        uploaded_file = st.file_uploader("모델 파일 업로드 (.pkcls)", type=["pkcls"])
        if uploaded_file is not None:
            model = load_model(model_bytes=uploaded_file.getvalue())

    st.divider()
    st.subheader("🚦 신호등 인원 기준 (월간)")
    # 학습 데이터 50개 역의 33%·67% 분위수(약 120만·200만 명)를 기본 임계값으로 설정
    green_limit = st.number_input("🟢 여유 기준 (명 미만)", value=1_200_000, step=100_000, format="%d")
    yellow_limit = st.number_input("🟡 보통 기준 (명 미만)", value=2_000_000, step=100_000, format="%d")

if model is None:
    st.info("좌측 사이드바에서 `subway_crowd_model.pkcls` 파일을 업로드하면 즉시 실행됩니다.")
    st.stop()

stations = get_station_catalog(model)

# 1) 호선 및 역 번호 선택
st.subheader("1️⃣ 호선 및 역 번호 선택")
col_line, col_station = st.columns(2)

lines = sorted({s["호선"] for s in stations})
with col_line:
    selected_line = st.selectbox("호선 선택", lines, index=0)

filtered_stations = sorted(
    [s for s in stations if s["호선"] == selected_line],
    key=lambda x: x["고유역번호"],
)

with col_station:
    selected_station = st.selectbox(
        "역 번호 (고유역번호 · 역명) 선택",
        filtered_stations,
        format_func=lambda s: f"[{s['고유역번호']}] {s['역명']}",
    )

# 실시간 예측 수행
monthly_pred = predict_ridership(model, selected_station)
daily_pred = monthly_pred / 30.0

if monthly_pred < green_limit:
    level_key, emoji, status_name, pill_color = "green", "🟢", "여유", "#28a745"
elif monthly_pred < yellow_limit:
    level_key, emoji, status_name, pill_color = "yellow", "🟡", "보통", "#d39e00"
else:
    level_key, emoji, status_name, pill_color = "red", "🔴", "혼잡", "#dc3545"

st.divider()

# 2) 대형 신호등 + 예측 수치 + 어르신·유모차 환승 팁
col_left, col_right = st.columns([1, 1.5], gap="large")

with col_left:
    st.subheader("2️⃣ 실시간 혼잡도 신호등")
    render_big_traffic_light(level_key, f"{emoji} {status_name}", pill_color)

with col_right:
    st.subheader(f"📊 {selected_line} [{selected_station['고유역번호']}] {selected_station['역명']} 예측 결과")

    k1, k2 = st.columns(2)
    k1.metric(
        label="월간 예상 승하차 인원수",
        value=f"{monthly_pred:,.0f} 명",
        delta=f"{emoji} {status_name} 단계",
        delta_color="off",
    )
    k2.metric(
        label="일평균 환산 승하차 인원",
        value=f"약 {daily_pred:,.0f} 명 / 일",
    )

    st.markdown("#### 👴👶 어르신·유모차 이용자 맞춤 여유 시간대 및 환승 팁")
    time_tip, transfer_tip, boarding_tip = build_accessibility_tips(
        level_key, selected_station["역명"], selected_line
    )

    st.info(f"🕒 **여유 시간대 안내**\n\n{time_tip}")
    st.success(f"🛗 **환승 및 이동 경로 팁**\n\n{transfer_tip}")
    st.warning(f"🚇 **안전 승하차 팁**\n\n{boarding_tip}")
