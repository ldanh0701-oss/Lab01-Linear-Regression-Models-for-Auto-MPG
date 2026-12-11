import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

# --- CẤU HÌNH TRANG ---
st.set_page_config(
    page_title="Auto MPG Predictor - Lab 01",
    page_icon="🚗",
    layout="wide"
)

import matplotlib.pyplot as plt

# Đồng bộ font Times New Roman cho các biểu đồ Matplotlib (có font dự phòng cho Linux/Cloud)
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]

# Đổi font giao diện Streamlit sang Times New Roman (giữ nguyên icon, công thức LaTeX và code)
st.markdown(
    """
    <style>
    html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stSidebar"],
    h1, h2, h3, h4, h5, h6, p, li, label, th, td, input, select, textarea,
    [data-testid="stMetricValue"], [data-testid="stMetricLabel"], [data-testid="stMetricDelta"],
    button[data-baseweb="tab"] p {
        font-family: 'Times New Roman', Times, serif !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

sns.set_theme(style="whitegrid")

# --- TẢI MÔ HÌNH & DỮ LIỆU ---
@st.cache_resource
def load_artifact():
    model_path = os.path.join("models", "best_model.pkl")
    return joblib.load(model_path)

@st.cache_data
def load_data():
    data_path = os.path.join("data", "auto_mpg_clean.csv")
    return pd.read_csv(data_path)

try:
    artifact = load_artifact()
    df = load_data()
except FileNotFoundError as e:
    st.error(f"Không tìm thấy file dữ liệu hoặc mô hình: {e}. Hãy đảm bảo bạn chạy lệnh `streamlit run app.py` tại thư mục gốc dự án.")
    st.stop()

model = artifact["model"]
feature_cols = artifact["feature_cols"]
smearing = artifact["smearing_factor"]
metrics = artifact["metrics"]
ranges = artifact["feature_ranges"]

# Hàm dự đoán chuẩn hóa cột const để tránh lệch kích thước trong statsmodels
def predict_mpg(weight_val, hp_val, year_val, origin_str):
    row = pd.DataFrame([{
        "const": 1.0,
        "weight": float(weight_val),
        "weight_sq": float(weight_val) ** 2,
        "horsepower": float(hp_val),
        "model_year": float(year_val),
        "origin_Europe": 1.0 if origin_str == "Europe" else 0.0,
        "origin_Japan": 1.0 if origin_str == "Japan" else 0.0,
    }])
    # Sắp xếp đúng thứ tự tham số của mô hình
    X_input = row[model.model.exog_names]
    pred_log = float(model.predict(X_input).iloc[0])
    return float(np.exp(pred_log) * smearing)

# --- THANH BÊN (SIDEBAR): NHẬP THÔNG SỐ XE ---
st.sidebar.header("Thông số kỹ thuật xe")
st.sidebar.markdown("Điều chỉnh các thuộc tính bên dưới để dự đoán mức tiêu thụ nhiên liệu:")

w_min, w_max, w_med = ranges["weight"]
weight = st.sidebar.slider(
    "Trọng lượng xe — Weight (lbs)",
    min_value=w_min, max_value=w_max, value=w_med, step=10
)
st.sidebar.caption(f"Quy đổi: ~**{weight * 0.453592:,.0f} kg**")

hp_min, hp_max, hp_med = ranges["horsepower"]
horsepower = st.sidebar.slider(
    "Công suất động cơ — Horsepower (HP)",
    min_value=hp_min, max_value=hp_max, value=hp_med, step=1
)

y_min, y_max, y_med = ranges["model_year"]
model_year_full = st.sidebar.slider(
    "Năm sản xuất — Model Year",
    min_value=1900 + y_min, max_value=1900 + y_max, value=1900 + y_med, step=1
)
model_year = model_year_full - 1900

origin = st.sidebar.selectbox(
    "Khu vực sản xuất — Origin",
    options=["USA", "Europe", "Japan"],
    index=0
)

# --- NỘI DUNG CHÍNH ---
st.title("Dự đoán mức tiêu thụ nhiên liệu ô tô (Auto MPG)")
st.markdown(
    f"**Mô hình triển khai:** `{artifact['model_name']}` | "
    "**Bộ dữ liệu:** UCI Auto MPG (392 mẫu)"
)

# Tính toán dự đoán
pred_mpg = predict_mpg(weight, horsepower, model_year, origin)
avg_mpg = float(df["mpg"].mean())
diff_mpg = pred_mpg - avg_mpg
km_per_liter = pred_mpg * 0.425144
liters_per_100km = 235.215 / pred_mpg

# --- HÀNG 1: THẺ KẾT QUẢ & CHỈ SỐ MÔ HÌNH ---
st.subheader("1. Kết quả dự đoán & Độ tin cậy mô hình")
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        label="Mức tiêu thụ dự đoán (MPG)",
        value=f"{pred_mpg:.2f} MPG",
        delta=f"{diff_mpg:+.2f} so với TB ({avg_mpg:.1f})"
    )
with col2:
    st.metric(
        label="Quy đổi hệ Mét",
        value=f"{liters_per_100km:.2f} L/100km",
        delta=f"{km_per_liter:.2f} km/L",
        delta_color="off"
    )
with col3:
    st.metric(
        label="Độ phù hợp tập Test (R²)",
        value=f"{metrics['Test R2 (MPG)']:.4f}",
        delta=f"Train Adj R²: {metrics['Train Adj R2']:.4f}",
        delta_color="off"
    )
with col4:
    st.metric(
        label="Sai số trung bình (Test RMSE)",
        value=f"± {metrics['Test RMSE (MPG)']:.2f} MPG",
        delta=f"MAE: {metrics['Test MAE (MPG)']:.2f} MPG",
        delta_color="off"
    )

st.divider()

# --- HÀNG 2: BIỂU ĐỒ TRỰC QUAN HÓA ---
st.subheader("2. Phân tích trực quan theo cấu hình đang chọn")
chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    # Biểu đồ 1: Đường cong MPG theo Weight khi giữ cố định HP, Year, Origin
    weight_grid = np.linspace(w_min, w_max, 120)
    mpg_curve = [predict_mpg(w, horsepower, model_year, origin) for w in weight_grid]

    fig1, ax1 = plt.subplots(figsize=(6.5, 4.2))
    sns.scatterplot(
        data=df, x="weight", y="mpg",
        alpha=0.35, color="#8c9eff", label="Dữ liệu thực tế (UCI)", ax=ax1
    )
    ax1.plot(
        weight_grid, mpg_curve,
        color="#1d2d61", linewidth=2.2,
        label=f"Đường hồi quy ({origin}, {horsepower} HP, {model_year_full})"
    )
    ax1.scatter(
        [weight], [pred_mpg],
        color="#e53935", s=160, zorder=5, marker="*",
        label=f"Xe đang chọn ({weight} lbs → {pred_mpg:.1f} MPG)"
    )
    ax1.set_title("Tác động của Trọng lượng (Weight) lên MPG")
    ax1.set_xlabel("Trọng lượng xe (lbs)")
    ax1.set_ylabel("Miles Per Gallon (MPG)")
    ax1.legend(loc="upper right", fontsize=8.5)
    plt.tight_layout()
    st.pyplot(fig1)

with chart_col2:
    # Biểu đồ 2: So sánh cùng cấu hình xe nếu sản xuất ở 3 khu vực khác nhau
    origins_list = ["USA", "Europe", "Japan"]
    origin_preds = [predict_mpg(weight, horsepower, model_year, org) for org in origins_list]
    colors = ["#e53935" if org == origin else "#90caf9" for org in origins_list]

    fig2, ax2 = plt.subplots(figsize=(6.5, 4.2))
    bars = ax2.bar(origins_list, origin_preds, color=colors, width=0.5)
    for bar, val in zip(bars, origin_preds):
        ax2.text(
            bar.get_x() + bar.get_width() / 2, val + 0.6,
            f"{val:.2f} MPG", ha="center", va="bottom", fontweight="bold"
        )
    ax2.set_ylim(0, max(origin_preds) * 1.18)
    ax2.set_title("So sánh MPG theo Khu vực sản xuất (cùng thông số)")
    ax2.set_xlabel("Khu vực sản xuất (Biến giả Origin)")
    ax2.set_ylabel("Dự đoán MPG")
    plt.tight_layout()
    st.pyplot(fig2)

st.divider()

# --- HÀNG 3: GIẢI THÍCH MÔ HÌNH & Ý NGHĨA THÔNG SỐ ---
st.subheader("3. Giải thích mô hình & Ý nghĩa các thông số")

tab_why, tab_params, tab_metrics = st.tabs([
    "Vì sao chọn Model 4?",
    "Giải thích thông số (Tính động theo xe đang chọn)",
    "Ý nghĩa các chỉ số đánh giá"
])

# --- TAB 1: LÝ DO LỰA CHỌN MÔ HÌNH ---
with tab_why:
    st.markdown(
        """
        Mô hình đang chạy trên ứng dụng là **Model 4: Log-Linear kết hợp đa thức bậc 2 (`log(MPG)` + `Weight²`)**,
        được chọn sau khi so sánh tiến hóa qua 4 phiên bản hồi quy tuyến tính OLS trên tập dữ liệu UCI Auto MPG:
        """
    )

    comp_df = pd.DataFrame([
        {
            "Phiên bản mô hình": "Model 1: Hồi quy đơn (Baseline)",
            "Biến đầu vào": "weight (1 biến)",
            "Train Adj R²": 0.6972,
            "Test R² (MPG)": 0.6533,
            "Test RMSE (MPG)": 4.206,
            "Hạn chế chính": "Thiếu thông tin động cơ, năm sản xuất; phần dư cong rõ rệt."
        },
        {
            "Phiên bản mô hình": "Model 2: Hồi quy bội đầy đủ",
            "Biến đầu vào": "Toàn bộ 8 biến",
            "Train Adj R²": 0.8242,
            "Test R² (MPG)": 0.7923,
            "Test RMSE (MPG)": 3.256,
            "Hạn chế chính": "Đa cộng tuyến nặng (VIF của displacement = 22.55, cylinders = 11.12)."
        },
        {
            "Phiên bản mô hình": "Model 3: Lọc VIF & p-value",
            "Biến đầu vào": "5 biến đã lọc (VIF < 5)",
            "Train Adj R²": 0.8227,
            "Test R² (MPG)": 0.7807,
            "Test RMSE (MPG)": 3.345,
            "Hạn chế chính": "Vẫn giả định quan hệ tuyến tính thuần túy, bị lệch ở xe quá nặng."
        },
        {
            "Phiên bản mô hình": "Model 4: Log(MPG) + Weight² (Được chọn)",
            "Biến đầu vào": "6 biến (thêm weight²)",
            "Train Adj R²": 0.8889,
            "Test R² (MPG)": 0.8573,
            "Test RMSE (MPG)": 2.699,
            "Hạn chế chính": "Tối ưu nhất: giảm 35.8% sai số RMSE so với Model 1, phần dư đạt chuẩn."
        }
    ])
    st.dataframe(comp_df, width="stretch", hide_index=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.info(
            "**1. Khử đa cộng tuyến (VIF < 5)**\n\n"
            "Loại bỏ `displacement` và `cylinders` vì trùng lặp thông tin kích thước động cơ với `weight`, "
            "giúp các hệ số hồi quy ổn định và không bị nhiễu dấu."
        )
    with c2:
        st.info(
            "**2. Nắm bắt độ cong phi tuyến (`Weight²`)**\n\n"
            "Thực tế vật lý cho thấy xe càng nặng thì càng tốn xăng, nhưng tốc độ giảm MPG chậm dần ở nhóm xe siêu nặng. "
            "Thành phần bậc 2 giúp đường hồi quy ôm sát dữ liệu thực tế."
        )
    with c3:
        st.info(
            "**3. Chuẩn hóa phân phối bằng `log(MPG)`**\n\n"
            "Biến đổi logarit đưa độ lệch của biến mục tiêu từ `0.46` về `-0.13`, "
            "khắc phục hiện tượng phương sai thay đổi (phần dư hình phễu) ở mô hình gốc."
        )

# --- TAB 2: GIẢI THÍCH CÁC THÔNG SỐ (TÍNH ĐỘNG) ---
with tab_params:
    params = model.params
    pvalues = model.pvalues

    st.markdown("**Phương trình hồi quy thực nghiệm của Model 4:**")
    st.latex(
        rf"\widehat{{\ln(\text{{MPG}})}} = {params['const']:.4f} "
        rf"{params['weight']:+.6f}\,\text{{Weight}} "
        rf"{params['weight_sq']:+.2e}\,\text{{Weight}}^2 "
        rf"{params['horsepower']:+.5f}\,\text{{HP}} "
        rf"{params['model_year']:+.4f}\,\text{{Year}} "
        rf"{params['origin_Europe']:+.4f}\,\text{{Europe}} "
        rf"{params['origin_Japan']:+.4f}\,\text{{Japan}}"
    )

    # Tính toán tác động biên trực tiếp tại cấu hình xe người dùng đang chọn
    mpg_plus_100w = predict_mpg(weight + 100, horsepower, model_year, origin)
    diff_100w = mpg_plus_100w - pred_mpg
    pct_100w = (mpg_plus_100w / pred_mpg - 1) * 100

    mpg_plus_10hp = predict_mpg(weight, horsepower + 10, model_year, origin)
    diff_10hp = mpg_plus_10hp - pred_mpg
    pct_10hp = (mpg_plus_10hp / pred_mpg - 1) * 100

    pct_1yr = (np.exp(params["model_year"]) - 1) * 100
    pct_eu = (np.exp(params["origin_Europe"]) - 1) * 100
    pct_jp = (np.exp(params["origin_Japan"]) - 1) * 100

    st.markdown(
        f"**Tác động thực tế của từng thông số (tính trực tiếp cho cấu hình `{weight:,} lbs`, `{horsepower} HP`, đời `{model_year_full}`, `{origin}`):**"
    )

    p_col1, p_col2 = st.columns(2)
    with p_col1:
        st.markdown(
            f"""
            * **Trọng lượng xe (`weight` & `weight²`):**
              Hệ số `weight` âm (`{params['weight']:.6f}`) và `weight²` dương (`{params['weight_sq']:.2e}`) cho thấy trọng lượng càng lớn thì xe càng hao xăng nhưng mức giảm thoải dần.
              *Tại mức `{weight:,} lbs` hiện tại, nếu xe nặng thêm **+100 lbs** (~45 kg), mức tiêu thụ thay đổi **{diff_100w:+.2f} MPG ({pct_100w:+.2f}%)**.*
            * **Công suất động cơ (`horsepower`):**
              Hệ số âm (`{params['horsepower']:.5f}`, `p = {pvalues['horsepower']:.4f}`) phản ánh động cơ mạnh hơn đòi hỏi đốt nhiều nhiên liệu hơn.
              *Nếu tăng thêm **+10 HP**, mức tiêu thụ thay đổi **{diff_10hp:+.2f} MPG ({pct_10hp:+.2f}%)**.*
            """
        )
    with p_col2:
        st.markdown(
            f"""
            * **Năm sản xuất (`model_year`):**
              Hệ số dương (`{params['model_year']:.4f}`, `p < 0.001`) thể hiện tiến bộ công nghệ tiết kiệm nhiên liệu giai đoạn 1970–1982.
              *Giữ nguyên thông số khác, mỗi năm đời xe mới hơn giúp tăng trung bình **{pct_1yr:+.2f}% MPG**.*
            * **Khu vực sản xuất (`origin` — nhóm chuẩn là `USA`):**
              Biến định tính được mã hóa thành biến giả lấy xe Mỹ làm gốc so sánh. Với cùng trọng lượng, mã lực và năm sản xuất:
              xe **Châu Âu** tiết kiệm hơn xe Mỹ **{pct_eu:+.2f}%**, còn xe **Nhật Bản** tiết kiệm hơn **{pct_jp:+.2f}%**.
            """
        )

    with st.expander("Xem bảng thống kê chi tiết (Coef, Std Err, t-stat, p-value) & Dữ liệu mẫu"):
        sub_tab1, sub_tab2 = st.tabs(["Bảng hệ số OLS (Model 4)", "Dữ liệu Auto MPG (20 dòng đầu)"])
        with sub_tab1:
            summary_df = pd.DataFrame({
                "Hệ số (Coef)": model.params,
                "Sai số chuẩn (Std Err)": model.bse,
                "t-statistic": model.tvalues,
                "p-value": model.pvalues
            }).round(6)
            st.dataframe(summary_df, width="stretch")
        with sub_tab2:
            st.dataframe(df.head(20), width="stretch")

# --- TAB 3: Ý NGHĨA CÁC CHỈ SỐ ĐÁNH GIÁ ---
with tab_metrics:
    st.markdown(
        f"""
        * **Hệ số xác định $R^2$ (`Test R² = {metrics['Test R2 (MPG)']:.4f}` | `Train Adj R² = {metrics['Train Adj R2']:.4f}`):**
          Cho biết mô hình giải thích được khoảng **85.7% – 88.9%** sự biến thiên về mức tiêu thụ nhiên liệu của các dòng xe dựa trên 4 nhóm đặc trưng đầu vào.
        * **Sai số toàn phương trung bình RMSE (`{metrics['Test RMSE (MPG)']:.3f} MPG`):**
          Độ lệch chuẩn trung bình giữa giá trị mô hình dự đoán và mức tiêu thụ thực tế trên tập kiểm tra (79 xe chưa từng thấy khi huấn luyện).
        * **Sai số tuyệt đối trung bình MAE (`{metrics['Test MAE (MPG)']:.3f} MPG`):**
          Trung bình mỗi lượt dự đoán chỉ chênh lệch khoảng **±{metrics['Test MAE (MPG)']:.2f} MPG** so với thực tế.
        * **Trị số thống kê `p-value`:**
          Dùng để kiểm định xem một biến có thực sự tác động lên `MPG` hay chỉ là ngẫu nhiên. Các biến có `p-value < 0.05` được xem là có ý nghĩa thống kê.
        """
    )