# Nhật ký thực hiện Project 14 — AdultIQ

Nhật ký được cập nhật theo tiến độ đã thực hiện và kết quả kiểm thử được ghi nhận. Những nội dung chưa có bằng chứng hoàn thành được giữ ở trạng thái đang thực hiện.

| Tuần | Công việc | Trạng thái | Ghi chú |
|---|---|---|---|
| 1 | Khởi tạo dự án, tải và tìm hiểu dữ liệu | Hoàn thành | Đã xây dựng cấu trúc dự án và quy trình tải/kiểm tra bộ dữ liệu Adult. |
| 2 | Tiền xử lý, chia tập dữ liệu và xây dựng baseline | Hoàn thành | Đã thực hiện quy trình Train/Validation/Test và lưu các tập dữ liệu. |
| 3 | Huấn luyện Logistic Regression và thực hiện thí nghiệm | Hoàn thành | Đã huấn luyện, so sánh cấu hình có/không sử dụng thuộc tính nhạy cảm và lựa chọn mô hình. |
| 4 | Đánh giá, phân tích lỗi và kiểm tra fairness | Hoàn thành | Đã có kết quả đánh giá trên Test, phân tích lỗi và chỉ số theo nhóm. |
| 5 | Xây dựng API, giao diện và kiểm thử | Hoàn thành phần kiểm thử cơ bản | FastAPI và Streamlit đã được xây dựng; bộ kiểm thử API ghi nhận 8/8 trường hợp PASSED. Cần kiểm tra tích hợp cuối với mô hình Joblib thật trước khi bàn giao. |
| 6 | Hoàn thiện báo cáo, slide và demo | Đang thực hiện | Cần hoàn thiện báo cáo, slide, kịch bản demo và kiểm tra toàn bộ sản phẩm trên máy trình diễn. |

## Kết quả kiểm thử API

Lần chạy kiểm thử được ghi nhận:

```text
8 passed, 2 warnings
```

Hai cảnh báo là `DeprecationWarning` liên quan đến `@app.on_event("startup")` của FastAPI. Đây không phải lỗi làm thất bại kiểm thử. Có thể cập nhật sang `lifespan` để loại bỏ cảnh báo.

## Ghi chú cập nhật

- Chỉ chuyển trạng thái sang “Hoàn thành” khi có mã nguồn, kết quả chạy hoặc sản phẩm tương ứng để đối chiếu.
- Kết quả kiểm thử bằng FakeModel xác nhận logic route và validation cơ bản; không thay thế kiểm thử tích hợp với Pipeline Joblib thực tế.
- Không ghi nhận báo cáo/slide/demo là hoàn thành cho đến khi các tài liệu đó đã được tạo và rà soát.
