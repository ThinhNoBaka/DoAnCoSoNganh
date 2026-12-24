# Hướng dẫn chạy: Kết hợp hai nhánh bằng Hợp nhất xác suất Softmax đa độ mịn

Notebook: `03_nhanh_hinh_hoc/4_ghep_theo_nguong/ghep_theo_nguong.ipynb`

## Đầu vào cần có sẵn
- `02_nhanh_hoc_sau/ket_qua/pytorch_result_1.mat` (đặc trưng ViT-B, lấy Top-5 DBA và cosine)
- `03_nhanh_hinh_hoc/3_descriptor/ket_qua/D_khoang_cach.npy` và `cau_hinh_chinh.json` (9 lưới tinh chỉnh Lebesgue từ `descriptor_kaggle.ipynb`)
- `01_du_lieu/DATASET/Dense_GPS_ALL.txt`

Không cần GPU, thời gian chạy khoảng 15 giây.

## Cách chạy lại
Mở `ghep_theo_nguong.ipynb` bằng kernel `.venv` rồi bấm **Run All**, hoặc chạy lệnh:
```powershell
.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace "03_nhanh_hinh_hoc\4_ghep_theo_nguong\ghep_theo_nguong.ipynb"
```

## Các file kết quả trong `03_nhanh_hinh_hoc/4_ghep_theo_nguong/ket_qua/`
| File | Nội dung |
|---|---|
| `chia_tune_eval.csv` | Danh sách 388 vị trí TUNE và 389 vị trí EVAL (`SEED = 0`) |
| `quet_w_softmax_tren_TUNE.csv` | Đường cong R@1 theo trọng số nhánh hình học `w` trên TUNE |
| `duong_R1_theo_w_va_tau_TUNE.png` | Biểu đồ chọn trọng số `w` (Softmax đa lưới) và ngưỡng `τ` (đối chứng) trên TUNE |
| `bang_so_sanh_EVAL.csv` | Bảng kết quả chính trên tập EVAL độc lập (`Chỉ DBA` vs `Softmax đa lưới`) |
| `bang_so_sanh_mo_rong.csv` | Bảng đối chứng đầy đủ cả 4 phương pháp kết hợp trên EVAL và Toàn tập (2.331 ảnh) |
| `ket_qua_ghep_nguong.json` | Tổng hợp toàn bộ tham số tối ưu, R@1, SDM@1, số ảnh sửa/hỏng và kiểm định McNemar |
| `tung_anh_EVAL.csv` | Chi tiết điểm cosine, khoảng cách đa lưới, xác suất hậu nghiệm và quyết định cho từng ảnh EVAL |
