# Nguồn dữ liệu — Adult Census Income

## 1. Thông tin bộ dữ liệu

- **Tên:** Adult (Census Income).
- **Nguồn:** UCI Machine Learning Repository.
- **Trang dữ liệu:** https://archive.ics.uci.edu/dataset/2/adult
- **DOI:** https://doi.org/10.24432/C5XW20
- **Mã bộ dữ liệu UCI:** `2`.
- **Giấy phép UCI công bố:** Creative Commons Attribution 4.0 (CC BY 4.0).
- **Cách tải trong dự án:** `ucimlrepo.fetch_ucirepo(id=2)`.
- **Ngày tải:** cập nhật theo ngày nhóm thực tế chạy script tải dữ liệu.

## 2. Quy tắc lưu trữ và xử lý

- Dữ liệu gốc được lưu trong `data/raw/`; không chỉnh sửa trực tiếp dữ liệu gốc.
- Các giá trị `?` cần được thống kê và xử lý ở giai đoạn tiền xử lý.
- Không tự động thay thế giá trị thiếu ngay trong giai đoạn tìm hiểu dữ liệu.
- Ghi rõ các bước biến đổi và đảm bảo chỉ học tham số tiền xử lý trên tập Train để tránh rò rỉ dữ liệu.

## 3. Trích dẫn

Becker, B. & Kohavi, R. (1996). *Adult* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5XW20.
