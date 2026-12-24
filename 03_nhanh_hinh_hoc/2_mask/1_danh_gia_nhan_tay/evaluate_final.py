"""E1c bước 2: đo IoU của mask SegFormer-B2 đã chưng cất (từ Mask2Former Swin-L) so với polygon vẽ tay.

Đọc các file labelme (.json) trong to_label/. Chỉ tính ảnh đã có file .json.
- Ảnh UAV:     {mã}_uav_H90.jpg  -> mô hình trò (segformer_distill, ngưỡng 0,5)
- Ảnh vệ tinh: {mã}_sat_H90.png  -> mô hình trò (segformer_distill, ngưỡng 0,5)
Ghi result_final.json và in bảng từng ảnh.

File này chỉ chứa hàm và hằng số. Các bước chạy nằm trong evaluate_final.ipynb cùng thư mục.
"""
from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

HERE = Path(__file__).parent
STUDENT = HERE.parent / "2_chung_cat_segformer" / "segformer_distill"   # mô hình học sinh sau chưng cất
TEACHER_ZIP = HERE.parent / "2_chung_cat_segformer" / "teacher_masks.zip"  # mask của mô hình thầy, xuất từ notebook e1d-denseuav-distill-v2
THRESHOLD = 0.5  # đúng config.json của gói mã


def labelme_mask(json_path: Path, size: tuple[int, int]) -> np.ndarray:
    """size = (rộng, cao). Điền các polygon `building` thành mask bool."""
    img = Image.new("L", size, 0)
    draw = ImageDraw.Draw(img)
    for shape in json.loads(json_path.read_text(encoding="utf-8"))["shapes"]:
        pts = [tuple(p) for p in shape["points"]]
        if len(pts) >= 3:
            draw.polygon(pts, fill=1)
    return np.asarray(img, bool)


def counts(pred: np.ndarray, gt: np.ndarray) -> dict:
    tp = int((pred & gt).sum()); fp = int((pred & ~gt).sum()); fn = int((~pred & gt).sum())
    return dict(tp=tp, fp=fp, fn=fn)


def scores(c: dict) -> dict:
    tp, fp, fn = c["tp"], c["fp"], c["fn"]
    return dict(iou=tp / max(tp + fp + fn, 1), precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1))


def load_student():
    from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForSemanticSegmentation.from_pretrained(str(STUDENT), use_safetensors=True).to(dev).eval()
    return model, AutoImageProcessor.from_pretrained(str(STUDENT)), dev


def predict(student, image: Image.Image) -> np.ndarray:
    model, proc, dev = student
    with torch.inference_mode():
        logits = model(**proc(images=image, return_tensors="pt").to(dev)).logits.float()
        p = torch.nn.functional.interpolate(logits, size=image.size[::-1], mode="bilinear", align_corners=False).softmax(1)[0, 1]
    return (p >= THRESHOLD).cpu().numpy()


def teacher_mask(zf: zipfile.ZipFile | None, loc: str, size: tuple[int, int]):
    name = f"train__drone__{loc}__H90.JPG.png"
    if zf is None or name not in zf.namelist():
        return None
    m = Image.open(io.BytesIO(zf.read(name))).convert("L")
    if m.size != size:
        m = m.resize(size, Image.NEAREST)
    return np.asarray(m) > 127


def summarize(rows: list[dict], key: str) -> dict:
    """Gộp theo ảnh có nhà (pooled IoU = cộng tp/fp/fn của mọi ảnh; trung bình IoU từng ảnh) và đếm điểm báo nhầm ở ảnh không có nhà."""
    with_b = [r for r in rows if r["gt_pixels"] > 0 and key in r]
    empty = [r for r in rows if r["gt_pixels"] == 0 and key in r]
    out = dict(so_anh_co_nha=len(with_b), so_anh_khong_nha=len(empty))
    if with_b:
        tot = {k: sum(r[key][k] for r in with_b) for k in ("tp", "fp", "fn")}
        out["pooled"] = scores(tot)
        out["mean_iou_tung_anh"] = float(np.mean([r[key]["iou"] for r in with_b]))
    if empty:
        out["ti_le_pixel_bao_nham_o_anh_khong_nha"] = float(np.mean([r[key]["fp"] / r["pixels"] for r in empty]))
    return out
