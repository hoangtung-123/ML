# Thẻ mô tả mô hình — AdultIQ (Model Card)

## 1. Thông tin tổng quan

- **Tên dự án:** AdultIQ — Phân loại thu nhập Adult (Project 14).
- **Bài toán:** Phân loại nhị phân mức thu nhập trong bộ dữ liệu Adult Census Income.
- **Hai lớp mục tiêu:** `<=50K` và `>50K` USD/năm theo nhãn của bộ dữ liệu.
- **Mô hình chính:** Logistic Regression.
- **Định dạng lưu:** Pipeline scikit-learn được tuần tự hóa bằng Joblib.
- **API:** FastAPI, endpoint `POST /api/demo-score`.
- **Giao diện:** Streamlit.

## 2. Mục đích sử dụng

Mô hình phục vụ học tập, nghiên cứu và minh họa quy trình phân loại nhị phân bằng học máy. Người dùng có thể nhập một bản ghi mẫu để nhận lớp dự đoán và xác suất ước lượng.

## 3. Những mục đích không được sử dụng

Không sử dụng mô hình cho:
- Tuyển dụng, sàng lọc ứng viên, quyết định tăng lương hoặc thăng chức.
- Quyết định tín dụng, bảo hiểm, nhà ở hoặc xét điều kiện hưởng quyền lợi.
- Xác minh hoặc khẳng định thu nhập thực tế của một cá nhân.
- Bất kỳ quyết định quan trọng nào ảnh hưởng đến quyền lợi cá nhân.

Kết quả là ước lượng thống kê từ dữ liệu lịch sử, không phải thông tin thu nhập đã được xác minh.

## 4. Dữ liệu sử dụng

Dự án sử dụng bộ dữ liệu **UCI Adult Census Income**.

Nguồn: https://archive.ics.uci.edu/dataset/2/adult

Ứng dụng nhận các đặc trưng tương ứng với Pipeline đã huấn luyện. Thứ tự đặc trưng được đọc từ gói mô hình đã lưu.

## 5. Đánh giá mô hình

Chỉ số đánh giá cuối cùng cần được lấy từ:

```text
reports/results/final_test_metrics.csv
```

Không thay thế kết quả Test bằng kết quả Validation. Validation được dùng để lựa chọn cấu hình/ngưỡng; Test được dùng cho đánh giá cuối cùng.

Các tệp kết quả phân tích nhóm gồm:
- `fairness_by_sex.csv`: kết quả theo giới tính.
- `fairness_by_race.csv`: kết quả theo chủng tộc.
- `fairness_intersectional.csv`: kết quả theo nhóm giao thoa giới tính và chủng tộc.

Khi diễn giải TPR, FPR, Precision, Recall, F1 và Selection Rate, cần xem đồng thời số lượng mẫu. Các nhóm có ít mẫu có thể tạo ra ước lượng thiếu ổn định.

## 6. Tính công bằng và hạn chế

Dữ liệu có các thuộc tính nhạy cảm như giới tính và chủng tộc. Hiệu năng mô hình có thể khác nhau giữa các nhóm. Báo cáo chỉ số theo nhóm là hoạt động kiểm tra rủi ro, không tự chứng minh quan hệ nhân quả hoặc khẳng định mô hình hoàn toàn công bằng.

Các hạn chế chính:
- Dữ liệu lịch sử có thể chứa thiên lệch xã hội và sai lệch thu thập.
- Dữ liệu có thể không đại diện cho dân số hiện tại hoặc quốc gia khác.
- Danh mục đầu vào có thể khác cách ghi nhận trong dữ liệu thực tế.
- Xác suất dự đoán không phải bằng chứng xác nhận thu nhập.
- Thay đổi ngưỡng phân loại làm thay đổi đánh đổi giữa False Positive và False Negative.

## 7. Triển khai và khả năng tái lập

Quá trình huấn luyện được thực hiện ngoại tuyến. Khi khởi động, API nạp Pipeline và cấu hình ngưỡng từ `models/`; mô hình không được huấn luyện lại cho từng yêu cầu.

Cần lưu giữ đồng bộ:
- `models/best_model_config.json`.
- File Joblib có tên được khai báo trong trường `selected_model`.
- Mã nguồn và danh sách thư viện phụ thuộc tương ứng.

## 8. Sử dụng có trách nhiệm

Chỉ sử dụng dữ liệu giả lập hoặc dữ liệu đã được ẩn danh phù hợp khi trình diễn. Cần thông báo rõ kết quả chỉ phục vụ học tập và nghiên cứu, không dùng làm căn cứ cho quyết định ảnh hưởng đến cá nhân.
