# Giai đoạn 2 – Tải và tìm hiểu dữ liệu

## 1. Tải dữ liệu
```powershell
python -m src.data_loader
```

Các tệp sẽ được lưu trong `data/raw/`:
- `adult_features.csv`: 14 đặc trưng.
- `adult_targets.csv`: nhãn thu nhập.
- `adult_full.csv`: dữ liệu ghép để kiểm tra.
- `adult_variables.csv`: mô tả biến từ UCI.
- `source_metadata.json`: nguồn và giấy phép.

## 2. Kiểm tra dữ liệu
```powershell
python -m src.inspect_data
```

Mở `reports/results/adult_data_profile.txt` để xem:
- Số dòng, số cột, tên cột và kiểu dữ liệu.
- Giá trị thiếu dạng NaN.
- Giá trị `?` (thường là cách biểu diễn thiếu trong bản Adult).
- Phân bố nhãn và tỷ lệ từng lớp.
- Thống kê mô tả.

## 3. Điều cần gửi để xác nhận hoàn thành
Gửi nội dung Terminal sau khi chạy hai lệnh trên, hoặc gửi file `adult_data_profile.txt`.
Chưa xóa dòng trùng, chưa thay `?`, chưa mã hóa, chưa chuẩn hóa và chưa chia train/test ở giai đoạn này.
