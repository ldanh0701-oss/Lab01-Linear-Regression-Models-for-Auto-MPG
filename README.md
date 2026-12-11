# Lab 01: Dự đoán Mức tiêu thụ Nhiên liệu Ô tô (Auto MPG) bằng Hồi quy Tuyến tính

Đồ án thực hành **Lab 01 — Môn Nhập môn Học máy** (Khoa Công nghệ Thông tin, Trường Đại học Khoa học Tự nhiên – ĐHQG-HCM).

## 1. Giới thiệu bài toán
Dự án xây dựng quy trình phân tích dữ liệu và huấn luyện mô hình Hồi quy tuyến tính (Ordinary Least Squares – OLS) trên bộ dữ liệu **UCI Auto MPG** (392 mẫu xe hoàn chỉnh) nhằm dự đoán mức tiêu thụ nhiên liệu (**Miles Per Gallon — MPG**) dựa trên các thông số kỹ thuật (`weight`, `horsepower`, `model_year`, `origin`).

Hệ thống trải qua lộ trình thiết kế **4 phiên bản mô hình tiến hóa**:
1. **Model 1 (Baseline):** Hồi quy tuyến tính đơn với biến `weight` ($\text{Test } R^2 = 0.6533$, $\text{RMSE} = 4.206\text{ MPG}$).
2. **Model 2 (Full Model):** Hồi quy bội đầy đủ 8 đặc trưng (kèm mã hóa biến giả cho khu vực xuất xứ `origin`).
3. **Model 3 (Feature Selection):** Loại bỏ các biến gây đa cộng tuyến nghiêm trọng (`displacement`, `cylinders`) và biến không có ý nghĩa thống kê, đưa toàn bộ hệ số $\text{VIF} < 5.0$.
4. **Model 4 (Optimal Model — Triển khai trên Web):** Biến đổi hàm cơ sở $\ln(\text{MPG})$ kết hợp đa thức bậc hai `weight²` và hệ số hiệu chỉnh *Duan's Smearing*, đạt **$\text{Test } R^2 = 0.8573$**, **$\text{Test RMSE} = 2.699\text{ MPG}$** (giảm $35.83\%$ sai số so với Model 1) và **$\text{Test MAE} = 1.988\text{ MPG}$**.

---

## 2. Cấu trúc thư mục dự án

```text
Lab01_AutoMPG/
├── data/
│   ├── auto_mpg_raw.csv          # Dữ liệu gốc tải từ UCI Machine Learning Repository
│   └── auto_mpg_clean.csv        # Dữ liệu sạch sau tiền xử lý (392 mẫu)
├── notebooks/
│   └── analysis.ipynb            # Toàn bộ mã nguồn EDA, huấn luyện 4 mô hình & kiểm định giả định
├── models/
│   └── best_model.pkl            # Mô hình tốt nhất (Model 4) kèm metadata & hệ số hiệu chỉnh
├── figures/                      # Các biểu đồ EDA, chẩn đoán phần dư và ảnh chụp giao diện Web
├── report/
│   └── Group08_report.pdf        # Báo cáo tổng kết đồ án (PDF)
├── demo/
│   └── demo_app.mp4              # Video demo trực quan ứng dụng Web
├── app.py                        # Mã nguồn ứng dụng Web tương tác (Streamlit)
├── requirements.txt              # Danh sách các thư viện Python cần thiết
└── README.md                     # Tài liệu hướng dẫn cài đặt và chạy dự án
```

---

## 3. Hướng dẫn cài đặt và chạy ứng dụng

### Bước 1: Cài đặt thư viện
Mở Terminal tại thư mục gốc của dự án và chạy lệnh:
```bash
pip install -r requirements.txt
```

### Bước 2: Khởi chạy Web App Streamlit
Tiếp tục chạy lệnh sau tại thư mục gốc (nơi chứa tệp `app.py`):
```bash
streamlit run app.py hoặc python -m streamlit run .\app.py
```
Ứng dụng sẽ tự động mở trên trình duyệt tại địa chỉ: `http://localhost:8501`.

---

## 4. Nhóm thực hiện (Group 08 - Lớp 24KHMT2)
* **Lê Đức Anh** - `24127013`
* **Nguyễn Thái Cường** - `24127336`
* **Nguyễn Cao Triết** - `24127572`
* **Nguyễn Thanh Tùng** - `24127583`

**Giảng viên hướng dẫn:** TS. Bùi Tiến Lên, Th.S Võ Nhật Tân.