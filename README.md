# AdultIQ --- Adult Income Classification

> **Project 14 \| Học máy cơ bản -- Lớp 124241**\
> Ứng dụng phân loại thu nhập từ bộ dữ liệu **UCI Adult Census Income**
> bằng Machine Learning, kết hợp đánh giá mô hình, phân tích lỗi và kiểm
> tra tính công bằng theo nhóm nhân khẩu học.

------------------------------------------------------------------------

## 1. Giới thiệu

AdultIQ dự đoán một mẫu dữ liệu thuộc nhóm thu nhập:

-   `<=50K`: thu nhập không vượt quá 50.000 USD/năm.
-   `>50K`: thu nhập vượt quá 50.000 USD/năm.

Mô hình chính của dự án là **Logistic Regression**. Các mô hình baseline
hoặc mô hình thay thế (nếu có trong kết quả thực nghiệm) được dùng để
đối chiếu, không thay đổi vai trò mô hình chính.

Ứng dụng được xây dựng theo hướng prototype phục vụ học tập và nghiên
cứu:

-   **Machine Learning:** Pandas, NumPy, scikit-learn.
-   **Model persistence:** Joblib.
-   **Backend:** FastAPI.
-   **Frontend:** Streamlit.
-   **Visualization:** biểu đồ và bảng kết quả hiển thị trực tiếp trên
    giao diện.

## 2. Chức năng chính

### 2.1 Overview

-   Giới thiệu bài toán và quy trình Machine Learning.
-   Hiển thị các chỉ số đánh giá trên tập Test như Accuracy, F1-score,
    ROC-AUC và PR-AUC (khi có file kết quả).

### 2.2 AI Prediction

-   Nhập thông tin mẫu theo các đặc trưng của Adult dataset.
-   Gửi dữ liệu từ Streamlit tới FastAPI.
-   Nhận nhãn dự đoán, xác suất thuộc nhóm `>50K` và ngưỡng quyết định
    từ mô hình.

### 2.3 Model Analytics

-   Xem các chỉ số hiệu năng trên tập Test.
-   Phân tích TPR, FPR và selection rate theo giới tính và chủng tộc.
-   Xem phân tích lỗi dự đoán và nhóm giao thoa giới tính -- chủng tộc
    (khi có dữ liệu kết quả tương ứng).

> **Responsible use:** Kết quả là ước lượng thống kê từ dữ liệu Adult,
> không xác nhận thu nhập thực tế của một cá nhân. Không sử dụng ứng
> dụng cho tuyển dụng, tín dụng hoặc quyết định có ảnh hưởng đến quyền
> lợi cá nhân.

## 3. Cấu trúc thư mục

Cấu trúc dưới đây mô tả các thành phần chính của dự án. Một số thư mục
hoặc file kết quả chỉ xuất hiện sau khi chạy các bước xử lý dữ liệu và
huấn luyện.

``` text
Adult_Income_Classification/
├── data/
│   ├── raw/                 # Dữ liệu gốc
│   ├── processed/           # Dữ liệu sau xử lý
│   └── splits/              # Train / Validation / Test
├── notebooks/               # Notebook khám phá và thực nghiệm
├── src/
│   ├── data_loader.py       # Đọc/tải dữ liệu
│   ├── inspect_data.py      # Kiểm tra dữ liệu (nếu sử dụng)
│   ├── prepare_data.py      # Chia tập dữ liệu, EDA
│   ├── preprocessing.py     # Tiền xử lý
│   ├── train.py             # Huấn luyện và chọn mô hình
│   ├── evaluate.py          # Đánh giá mô hình
│   ├── fairness.py          # Đánh giá theo nhóm
│   └── error_analysis.py    # Phân tích lỗi (nếu sử dụng)
├── models/                  # Pipeline/model và cấu hình đã lưu
├── api/
│   └── main.py              # FastAPI backend
├── app/
│   └── app.py               # Streamlit frontend (AdultIQ)
├── reports/
│   ├── figures/             # Biểu đồ EDA/đánh giá
│   └── results/             # CSV kết quả và báo cáo
├── tests/                   # Kiểm thử
├── requirements.txt
└── README.md
```

Tên file trong `src/` có thể khác tùy phiên bản mã nguồn đang sử dụng.
Hãy đối chiếu với các file thực tế trong thư mục dự án trước khi chạy
từng script.

## 4. Cài đặt môi trường

### Yêu cầu

-   Python 3.10 trở lên (khuyến nghị dùng một phiên bản Python tương
    thích với các thư viện trong `requirements.txt`).
-   VS Code hoặc IDE Python tương đương.
-   Kết nối Internet nếu cần tải dataset hoặc cài thư viện lần đầu.

### Windows PowerShell

Mở Terminal tại thư mục gốc `Adult_Income_Classification`:

``` powershell
# Tạo môi trường ảo
python -m venv .venv

# Kích hoạt môi trường ảo
.\.venv\Scripts\Activate.ps1

# Cập nhật pip
python -m pip install --upgrade pip

# Cài các thư viện của dự án
python -m pip install -r requirements.txt
```

Nếu PowerShell chặn kích hoạt môi trường ảo, có thể chạy Python trong
môi trường ảo bằng đường dẫn trực tiếp hoặc điều chỉnh Execution Policy
theo chính sách máy đang sử dụng.

## 5. Chuẩn bị dữ liệu và huấn luyện

1.  Đặt dữ liệu Adult gốc vào `data/raw/` hoặc chạy script tải dữ liệu
    đang được dự án sử dụng.
2.  Kiểm tra tên cột, kiểu dữ liệu, giá trị thiếu và nhãn mục tiêu.
3.  Chia dữ liệu thành Train, Validation và Test trước khi học các bước
    tiền xử lý.
4.  Chỉ fit bộ tiền xử lý trên Train; áp dụng cùng bộ biến đổi lên
    Validation và Test.
5.  Huấn luyện baseline và Logistic Regression.
6.  Chọn cấu hình/ngưỡng trên Validation theo tiêu chí đã xác định.
7.  Chỉ sử dụng Test để báo cáo đánh giá cuối cùng.
8.  Chạy phân tích lỗi và fairness audit trên kết quả Test.

Trong cấu hình thực nghiệm đã triển khai, tỷ lệ chia dữ liệu được sử
dụng là **70% Train / 15% Validation / 15% Test**, với `random_state=42`
và phân tầng theo nhãn. Nếu cấu hình trong mã nguồn hiện tại đã thay
đổi, hãy lấy cấu hình thực tế trong script và báo cáo làm chuẩn.

> Không fit scaler, encoder hoặc bất kỳ bước tiền xử lý học từ dữ liệu
> nào trên toàn bộ dataset trước khi chia tập. Cách làm đó có thể gây
> data leakage.

## 6. Chạy ứng dụng AdultIQ

Ứng dụng gồm hai tiến trình độc lập: FastAPI backend và Streamlit
frontend. Mở **hai cửa sổ Terminal** tại thư mục gốc dự án và kích hoạt
cùng môi trường `.venv`.

### Terminal 1 --- chạy FastAPI

``` powershell
python -m uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

Kiểm tra: - API root/health (nếu được khai báo trong phiên bản
backend). - Swagger UI: `http://127.0.0.1:8000/docs`

Endpoint dự đoán được frontend sử dụng:

``` text
POST http://127.0.0.1:8000/api/demo-score
```

Dữ liệu gửi lên có dạng tổng quát:

``` json
{
  "features": {
    "age": 35,
    "workclass": "Private",
    "fnlwgt": 100000,
    "education": "Bachelors",
    "education-num": 13,
    "marital-status": "Never-married",
    "occupation": "Exec-managerial",
    "relationship": "Not-in-family",
    "race": "White",
    "sex": "Male",
    "capital-gain": 0,
    "capital-loss": 0,
    "hours-per-week": 40,
    "native-country": "United-States"
  }
}
```

Tên trường và kiểu dữ liệu phải khớp với schema trong `api/main.py` và
đặc trưng dùng khi huấn luyện.

### Terminal 2 --- chạy Streamlit

``` powershell
python -m streamlit run app/app.py
```

Mở địa chỉ Local URL được Streamlit hiển thị trong Terminal (thường là
`http://localhost:8501`).

**Thứ tự khởi chạy:** chạy FastAPI trước, sau đó chạy Streamlit. Nếu
frontend báo không kết nối được API, kiểm tra backend có đang chạy tại
cổng `8000` hay không.

## 7. Các file kết quả

Giao diện đọc các file trong `reports/results/` nếu chúng tồn tại:

  -----------------------------------------------------------------------
  File                                Nội dung
  ----------------------------------- -----------------------------------
  `final_test_metrics.csv`            Chỉ số đánh giá cuối cùng trên Test

  `fairness_by_sex.csv`               Kết quả theo nhóm giới tính

  `fairness_by_race.csv`              Kết quả theo nhóm chủng tộc

  `fairness_intersectional.csv`       Phân tích giao thoa giới tính và
                                      chủng tộc

  `error_summary.csv`                 Tổng hợp lỗi dự đoán
  -----------------------------------------------------------------------

Các file kết quả có thể được tạo bởi script đánh giá/fairness tương ứng.
Nếu giao diện thông báo không tìm thấy file, hãy kiểm tra đúng đường
dẫn, tên file và chạy bước tạo báo cáo trước.

## 8. Chỉ số đánh giá

-   **Accuracy:** tỷ lệ dự đoán đúng trên tổng số mẫu.
-   **Precision:** trong các mẫu được dự đoán `>50K`, tỷ lệ thực sự
    thuộc nhóm `>50K`.
-   **Recall / TPR:** tỷ lệ mẫu thực sự `>50K` được mô hình nhận diện
    đúng.
-   **F1-score:** trung bình điều hòa của Precision và Recall.
-   **ROC-AUC:** khả năng xếp hạng/phân biệt hai lớp trên các ngưỡng.
-   **PR-AUC:** đánh giá chất lượng Precision--Recall, đặc biệt hữu ích
    khi phân bố lớp không cân bằng.
-   **FPR:** tỷ lệ mẫu âm tính bị dự đoán nhầm thành dương tính.
-   **Selection rate:** tỷ lệ mẫu trong nhóm được mô hình dự đoán thuộc
    lớp dương.

Khi so sánh các nhóm, cần xem đồng thời số lượng mẫu và số mẫu dương/âm.
Các nhóm nhỏ có thể tạo ra ước lượng TPR/FPR thiếu ổn định; chênh lệch
chỉ số mô tả không tự chứng minh quan hệ nhân quả.

## 9. Xử lý sự cố thường gặp

  -----------------------------------------------------------------------
  Hiện tượng                          Cách kiểm tra
  ----------------------------------- -----------------------------------
  `ModuleNotFoundError`               Kích hoạt đúng `.venv`, sau đó cài
                                      lại `requirements.txt`.

  Không kết nối được API              Chạy FastAPI ở cổng `8000`; kiểm
                                      tra `API_URL` trong `app/app.py`.

  Không tìm thấy model/config         Kiểm tra file model và cấu hình
                                      trong `models/`, đồng thời đối
                                      chiếu đường dẫn mà `api/main.py`
                                      đang đọc.

  Không hiển thị KPI/bảng fairness    Kiểm tra các file CSV trong
                                      `reports/results/` và tên cột.

  Sai số cột khi dự đoán              Đảm bảo 14 trường đầu vào khớp
                                      schema API và pipeline đã huấn
                                      luyện.

  Cổng đã được sử dụng                Dừng tiến trình cũ hoặc chọn cổng
                                      khác và cập nhật URL tương ứng.
  -----------------------------------------------------------------------

## 10. Công nghệ sử dụng

  Thành phần         Công nghệ
  ------------------ ------------------------------------------------------
  Ngôn ngữ           Python
  Xử lý dữ liệu      Pandas, NumPy
  Machine Learning   scikit-learn
  Lưu mô hình        Joblib
  Backend API        FastAPI, Uvicorn
  Giao diện          Streamlit
  Biểu đồ            Streamlit charts / Matplotlib (tùy bước thực nghiệm)

## 11. Nguồn dữ liệu và tham khảo

-   **UCI Machine Learning Repository -- Adult:**
    https://archive.ics.uci.edu/dataset/2/adult
-   Bộ dữ liệu Adult Census Income được sử dụng cho mục tiêu học tập và
    nghiên cứu. Hãy giữ thông tin nguồn và điều khoản sử dụng dữ liệu
    trong báo cáo dự án.
-   Các bước xử lý, cấu hình mô hình và số liệu báo cáo cần được đối
    chiếu với mã nguồn và kết quả thực nghiệm thực tế của nhóm.

## 12. Trạng thái dự án

AdultIQ hiện có các thành phần chính: pipeline phân loại Logistic
Regression, đánh giá trên tập Test, phân tích lỗi/fairness và ứng dụng
demo FastAPI + Streamlit. Trước khi nộp, cần kiểm tra lại toàn bộ file
nguồn, model/config, dữ liệu kết quả và hướng dẫn chạy trên đúng máy
triển khai.

------------------------------------------------------------------------

**AdultIQ --- Adult Income Classification**\
*Educational prototype · Machine Learning · FastAPI + Streamlit*
