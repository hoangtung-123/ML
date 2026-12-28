# Ví dụ sử dụng API — AdultIQ

Tài liệu hướng dẫn kiểm tra API dự đoán bằng Swagger UI hoặc công cụ gửi HTTP request.

## 1. Khởi động Backend

Chạy tại thư mục gốc dự án:

```powershell
python -m uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

Mở Swagger UI tại `http://127.0.0.1:8000/docs`.

## 2. Kiểm tra trạng thái

- **Phương thức:** `GET`
- **Đường dẫn:** `/health`

Phản hồi mẫu:

```json
{
  "status": "healthy",
  "model_loaded": true
}
```

## 3. Gửi yêu cầu dự đoán

- **Phương thức:** `POST`
- **Đường dẫn:** `/api/demo-score`
- **Content-Type:** `application/json`

Dữ liệu đầu vào minh họa:

```json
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

Phản hồi minh họa:

```json
{
  "success": true,
  "model": "logistic_with_sensitive",
  "prediction": ">50K",
  "probability_over_50K": 0.6,
  "probability_under_or_equal_50K": 0.4,
  "threshold": 0.35,
  "disclaimer": "Kết quả chỉ phục vụ học tập và nghiên cứu. Không sử dụng cho quyết định tuyển dụng hoặc tín dụng."
}
```

Các giá trị xác suất và nhãn ở trên chỉ minh họa cấu trúc JSON, không phải kết quả cố định. Kết quả thực tế phụ thuộc dữ liệu đầu vào, Pipeline đã lưu và ngưỡng trong cấu hình.

## 4. Kiểm tra dữ liệu đầu vào và mã lỗi

API trả về `422` khi dữ liệu thiếu, rỗng, sai kiểu hoặc vi phạm miền giá trị được kiểm tra. Ví dụ:

- Thiếu một hoặc nhiều đặc trưng bắt buộc.
- Giá trị đầu vào bị để trống.
- Trường số không thể chuyển đổi thành số.
- `age` ngoài khoảng 17–100.
- `education-num` ngoài khoảng 1–16.
- `hours-per-week` ngoài khoảng 1–99.
- Giá trị số âm ở trường không cho phép.

API có thể trả về `503` nếu mô hình chưa được nạp và `500` nếu xảy ra lỗi trong quá trình dự đoán.

## 5. Kiểm thử

Kiểm tra thủ công tại `http://127.0.0.1:8000/docs`, hoặc chạy:

```powershell
python -m pytest tests/test_api.py -v
```

Bộ kiểm thử hiện tại đã ghi nhận 8 trường hợp PASSED. Các test sử dụng mô hình giả lập để kiểm tra route và validation; vẫn cần chạy thử với Pipeline Joblib thật để xác nhận tích hợp đầu-cuối.
