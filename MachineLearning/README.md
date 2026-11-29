# Dự Đoán Khả Năng Khách Hàng Hủy Đặt Phòng Khách Sạn (Hotel Booking Cancellation Prediction)

Đồ án cuối kỳ môn **Machine Learning** giải quyết bài toán phân loại nhị phân dự đoán khả năng khách hàng hủy đặt phòng (`is_canceled` $\in \{0, 1\}$) theo giả định mốc dự đoán tại thời điểm xác nhận đặt phòng (*Booking Confirmation*).

---

## 1. Nguồn Dữ Liệu

- **Bộ dữ liệu:** *Hotel Booking Demand Datasets* (`data/raw/hotel_bookings.csv`, `119.390` dòng $\times$ `32` cột, giai đoạn `07/2015 – 08/2017` tại 2 khách sạn ở Bồ Đào Nha: *City Hotel* và *Resort Hotel*).
- **Tài liệu gốc:** Antonio, N., de Almeida, A., & Nunes, L. (2019). *Hotel booking demand datasets*. Data in Brief, 22, 41–49. DOI: [10.1016/j.dib.2018.11.126](https://doi.org/10.1016/j.dib.2018.11.126).

---

## 2. Cấu Trúc Thư Mục & Thứ Tự Chạy

```text
MachineLearning/
├── data/
│   ├── raw/hotel_bookings.csv        # Dữ liệu gốc (chỉ đọc)
│   └── processed/                    # 4 tập CSV đã xử lý & feature_metadata.json
├── eda_figures/                      # 13 biểu đồ học thuật 300 DPI (01–06, 03b, 07–12)
├── models/                           # Các trained pipelines (.joblib), OOF (.pkl), kết quả (.csv, .json)
├── notebooks/
│   ├── 01_eda.ipynb                  # Bước 1: Basic EDA -> Data Cleaning -> Main EDA
│   ├── 02_preprocessing_fe.ipynb     # Bước 2: Cleaning, kiểm soát Leakage, FE (33 features) & Chia tập kép
│   ├── 03_modeling_tuning.ipynb      # Bước 3: StratifiedGroupKFold 5-Fold CV, 6 thuật toán, Optuna & Independent OOT
│   └── 04_evaluation_report.ipynb    # Bước 4: Đánh giá độc lập (Evaluation-only), OOF Threshold, Gain Importance & Báo cáo
└── README.md
```

**Thứ tự chạy tái lập từ đầu:** `01_eda.ipynb` $\rightarrow$ `02_preprocessing_fe.ipynb` $\rightarrow$ `03_modeling_tuning.ipynb` $\rightarrow$ `04_evaluation_report.ipynb`.

---

## 3. Môi Trường & Phiên Bản Thư Viện Thực Tế

Dự án được thực thi và kiểm chứng trên môi trường Conda `ml` (**Python `3.11.17`**). Cài đặt nhanh từ tệp gốc [`../req.txt`](../req.txt):

```bash
pip install -r ../req.txt
```

| Thư viện | Phiên bản thực tế | Vai trò chính |
| :--- | :---: | :--- |
| `numpy` | `2.4.6` | Tính toán mảng & đại số số học |
| `pandas` | `3.1.0` | Xử lý bảng dữ liệu & kiểm toán |
| `scikit-learn` | `1.9.1` | `Pipeline`, `ColumnTransformer`, `StratifiedGroupKFold`, Baseline & Metrics |
| `lightgbm` | `4.7.0` | Mô hình GBDT chính (Stratified & OOT Final Models) |
| `xgboost` | `3.2.0` | Mô hình GBDT so sánh |
| `catboost` | `1.2.10` | Mô hình GBDT so sánh |
| `optuna` | `5.1.0` | Tối ưu siêu tham số trên CV ROC-AUC |
| `matplotlib` | `3.11.2` | Trực quan hóa 300 DPI |
| `seaborn` | `0.13.2` | Biểu đồ thống kê & Heatmap |
| `joblib` | `1.6.0` | Lưu và tải lại `Pipeline` (`.joblib`) |
| `ipykernel` | `7.4.0` | Thực thi Jupyter Notebooks |

---

## 4. Tóm Tắt Phương Pháp & Kết Quả Chính

- **Làm sạch & Kiểm soát Leakage (`119.209` bản ghi, `33` features):** Loại `180` dòng tổng khách xác định bằng `0` (`min_count=3`) và `1` dòng `adr < 0`; giữ duplicates hợp lệ và kiểm soát chống trùng mẫu bằng `StratifiedGroupKFold` (`0` fingerprint overlap sau đọc lại CSV). Loại `7` cột rò rỉ/nghi vấn (`reservation_status`, `reservation_status_date`, `assigned_room_type`, `booking_changes`, `days_in_waiting_list`, `deposit_type`, `adr`).
- **6 thuật toán đánh giá trên `test_strat.csv` (`n = 23.833`, ngưỡng `0.50`):**

| Mô hình | CV ROC-AUC | Test ROC-AUC | Test Average Precision | Test F1 (`0.50`) | Log Loss |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **LightGBM (Optuna)** | **0.9431** | **0.9439** | **0.9176** | **0.8135** | **0.2851** |
| CatBoost (Optuna) | 0.9414 | 0.9415 | 0.9152 | 0.8090 | 0.2916 |
| XGBoost (Initial Config) | 0.9387 | 0.9373 | 0.9082 | 0.8004 | 0.3023 |
| Random Forest (Baseline) | 0.9295 | 0.9294 | 0.8991 | 0.7636 | 0.3602 |
| Decision Tree (Baseline) | 0.9207 | 0.9149 | 0.8732 | 0.7746 | 0.3606 |
| Logistic Regression (Baseline) | 0.8983 | 0.8918 | 0.8470 | 0.7301 | 0.3897 |

- **Đối chiếu 2 kịch bản Final Model (Train – CV – Test & Tối ưu Ngưỡng OOF độc lập):**

| Kịch bản | Final Model | Train ROC-AUC | CV ROC-AUC | Test ROC-AUC | Test AP | Ngưỡng OOF ($\tau^*$) | Test F1 ($\tau^*$) | Test Recall ($\tau^*$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stratified Holdout** (`n = 23.833`) | `LightGBM (Optuna)` | `0.9775` | `0.9431` | **`0.9439`** | **`0.9176`** | `0.40` | **`0.8193`** | `0.8504` |
| **Independent OOT** (`n = 22.177`, `arrival >= 2017-05-01`) | `LightGBM (OOT Optuna)` | `0.9851` | `0.9499` | **`0.8896`** | **`0.8483`** | `0.39` | **`0.7489`** | `0.7532` |
