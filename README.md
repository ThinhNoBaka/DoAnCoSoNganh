# Định vị UAV trong điều kiện không có GPS bằng học sâu

Đồ án giải quyết bài toán tự định vị UAV không cần GPS bằng cách đối chiếu ảnh UAV chụp thẳng đứng với cơ sở dữ liệu ảnh vệ tinh đã gắn tọa độ địa lý (sử dụng bộ dữ liệu **DenseUAV**).

Hệ thống hoàn chỉnh kết hợp hai nhánh song song và hợp nhất bằng hàm **Softmax**:
- **Nhánh học sâu:** mô hình **Siamese ViT-B kết hợp LPN** (vector 1.536 chiều) và **DBA theo vị trí** để lọc nhanh Top-5 ứng viên có độ tương đồng cosine cao nhất.
- **Nhánh hình học:** dùng **SegFormer-B2** tách mask công trình, đa giác hóa về đơn vị mét, trích xuất **vector hình dạng tích phân Lebesgue đa đỉnh** với hàm trọng số giảm dần $f_{\mathrm{decay}}$, so khớp tập đỉnh bằng **FLANN Top-3** kết hợp kiểm tra nhất quán tịnh tiến $\Delta t$ ($\varepsilon = 5{,}0\text{ m}$) và lấy trung bình trên 9 cấu hình lưới cực.

## Kết quả chính (DenseUAV)

- **ViT-B (LPN) ảnh đơn (2.331 truy vấn):** R@1 = `88,29%`, R@5 = `97,73%`, SDM@1 = `90,23%`.
- **ViT-B (LPN) + DBA (2.331 truy vấn):** R@1 = `91,16%`, R@5 = `99,40%`, SDM@1 = `92,83%`.
- **Mô hình hoàn chỉnh trên tập EVAL độc lập (1.167 truy vấn):** R@1 tăng từ `90,75%` (chỉ DBA) lên **`91,86%`** (`+1,11%`, sửa đúng 23 / sai 10, $p = 0{,}0351$), SDM@1 tăng từ `92,48%` lên **`93,63%`**, sai số trung bình giảm từ `77,8 m` xuống **`56,6 m`**.

## Cấu trúc thư mục

- `01_du_lieu/` — Tọa độ GPS và nơi đặt bộ ảnh DenseUAV (`DATASET/train`, `DATASET/test`).
- `02_nhanh_hoc_sau/` — Notebook huấn luyện ViT-B + LPN (Kaggle), chạy DBA và kết quả đánh giá.
- `03_nhanh_hinh_hoc/` — Hiệu chuẩn tỉ lệ không gian / hướng Bắc, tách mask công trình (SegFormer-B2), trích xuất descriptor Lebesgue đa đỉnh và hợp nhất hai nhánh bằng Softmax.
- `04_kiem_thu/` — Kiểm thử độ bền vững dưới 5 nhóm biến đổi ảnh (18 mức trên tập EVAL) và notebook demo định vị một ảnh / đo thời gian chạy cho hệ thống ViT-B hoàn chỉnh.
- `05_bao_cao/` — Mã nguồn báo cáo LaTeX (`bao_cao_latex_chinh/`), tài nguyên vẽ sơ đồ `.drawio` và hình minh họa dùng cho slide / báo cáo.

## Cài đặt và chạy

1. Tạo môi trường Python 3.10 và cài thư viện (Windows):
   ```bat
   tao_moi_truong.bat
   ```
2. Chuẩn bị dữ liệu và trọng số nặng (không lưu trên GitHub do giới hạn 100 MB):
   - Tải bộ ảnh **DenseUAV** và đặt thư mục `train/`, `test/` vào `01_du_lieu/DATASET/`.
   - Đặt trọng số ViT-B (`net_119.pth`) vào `02_nhanh_hoc_sau/mo_hinh/`.
   - Đặt tệp đặc trưng (`pytorch_result_1.mat`) vào `02_nhanh_hoc_sau/ket_qua/`.
   - Đặt trọng số SegFormer-B2 (`model.safetensors`) vào `03_nhanh_hinh_hoc/2_mask/2_chung_cat_segformer/segformer_distill/`.
3. Chạy các script / notebook trong từng thư mục theo thứ tự `02_nhanh_hoc_sau` → `03_nhanh_hinh_hoc` → `04_kiem_thu` (ví dụ `04_kiem_thu/chay_nhom3_vitb.py`).
