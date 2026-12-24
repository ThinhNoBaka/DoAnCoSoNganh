# -*- coding: utf-8 -*-
"""
Kiểm thử Nhóm 3 (5 nhóm biến đổi ảnh, 18 mức) cho hệ thống ViT-B (LPN) + DBA + Nhánh Hình học (Softmax đa lưới)
trên tập EVAL độc lập (1.167 truy vấn).

Tối ưu cho GTX 1650 Max-Q (4 GB VRAM, TU117):
- Tách riêng 2 giai đoạn để không bao giờ nạp 2 mô hình cùng lúc vào VRAM:
  + Giai đoạn A: Chỉ nạp ViT-B (FP32 + SDPA, bs=16 — nhanh gấp 3.4x so với FP16 trên TU117), lưu Top-5 DBA của 18 mức.
  + Giai đoạn B: Giải phóng ViT-B, chỉ nạp SegFormer-B2 (FP32, bs=2) và áp dụng tỉa chính xác toán học (exact pruning):
    chỉ chạy nhánh hình học cho các truy vấn có p1[0] - p1[1] < 2/3 (với w = 0.40).
"""
from __future__ import annotations

import csv
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import scipy.io
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

ROOT = Path(r"d:\Đồ án (làm lại)")
sys.path.insert(0, str(ROOT / "03_nhanh_hinh_hoc" / "3_descriptor"))
import descriptor_baibao as db

DATA = ROOT / "01_du_lieu" / "DATASET"
MAT = ROOT / "02_nhanh_hoc_sau" / "ket_qua" / "pytorch_result_1.mat"
CKPT = ROOT / "02_nhanh_hoc_sau" / "mo_hinh" / "net_119.pth"
EVAL_CSV = ROOT / "03_nhanh_hinh_hoc" / "4_ghep_theo_nguong" / "ket_qua" / "tung_anh_EVAL.csv"
R_JSON = ROOT / "03_nhanh_hinh_hoc" / "3_descriptor" / "ket_qua" / "R.json"
TI_LE_FILE = ROOT / "03_nhanh_hinh_hoc" / "1_ti_le_goc" / "ti_le.txt"
OUT_DIR = ROOT / "04_kiem_thu" / "ket_qua_hai_nhanh"
STAGEA_DIR = OUT_DIR / "vitb_nhom3_stageA"
OUT_DIR.mkdir(parents=True, exist_ok=True)
STAGEA_DIR.mkdir(parents=True, exist_ok=True)

OUT_CSV = OUT_DIR / "nhom3_ket_qua_vitb.csv"
OUT_FIG = ROOT / "05_bao_cao" / "tai_nguyen_slide" / "nhom3_duong_R1_vitb.png"
LATEX_FIG = ROOT / "05_bao_cao" / "bao_cao_latex_chinh" / "images" / "nhom3_duong_R1_vitb.png"

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 0
SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

T1 = 0.05
T2 = 0.08
W_GEOM = 0.40
PRUNE_GAP = W_GEOM / (1.0 - W_GEOM)  # 2/3

ti_le = json.loads(TI_LE_FILE.read_text(encoding="utf-8"))
UAV_MPP = {int(k): float(v) for k, v in ti_le["UAV_MPP_512"].items()}
SAT_MPP = {int(k): float(v) for k, v in ti_le["SAT_MPP_512"].items()}
ROT_UP = {int(k): [float(x) for x in v] for k, v in ti_le["ROT_UP"].items()}
R_VAL = float(json.loads(R_JSON.read_text(encoding="utf-8"))["R_m"])


# --- 1. Mô hình ViT-B + LPN (block=2) khớp 1.000000 với pytorch_result_1.mat ---
class Block(nn.Module):
    def __init__(self, d=768, h=12):
        super().__init__()
        self.h = h
        self.norm1 = nn.LayerNorm(d, eps=1e-6)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.norm2 = nn.LayerNorm(d, eps=1e-6)
        self.fc1 = nn.Linear(d, 4 * d)
        self.fc2 = nn.Linear(4 * d, d)
        self.act = nn.GELU()

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(B, N, 3, self.h, C // self.h).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2]).transpose(1, 2).reshape(B, N, C)
        x = x + self.proj(y)
        return x + self.fc2(self.act(self.fc1(self.norm2(x))))


class ViT_LPN(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch = nn.Conv2d(3, 768, 16, 16)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 768))
        self.pos_embed = nn.Parameter(torch.zeros(1, 197, 768))
        self.blocks = nn.ModuleList([Block() for _ in range(12)])
        self.norm = nn.LayerNorm(768, eps=1e-6)
        self.fc_g = nn.Linear(768, 512)
        self.bn_g = nn.BatchNorm1d(512)
        self.fc_1 = nn.Linear(768, 512)
        self.bn_1 = nn.BatchNorm1d(512)
        self.fc_2 = nn.Linear(768, 512)
        self.bn_2 = nn.BatchNorm1d(512)

    def forward_one(self, x):
        x = self.patch(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls_token.expand(x.shape[0], -1, -1), x], 1) + self.pos_embed
        for b in self.blocks:
            x = b(x)
        x = self.norm(x)
        c = x[:, 0]
        s = x[:, 1:].transpose(1, 2).reshape(-1, 768, 14, 14)
        r1 = s[:, :, 4:10, 4:10].mean(dim=(2, 3))
        s2 = s.clone()
        s2[:, :, 4:10, 4:10] = 0.0
        r2 = s2.mean(dim=(2, 3))
        fg = self.bn_g(self.fc_g(c))
        f1 = self.bn_1(self.fc_1(r1))
        f2 = self.bn_2(self.fc_2(r2))
        return torch.stack([fg, f1, f2], dim=2)  # (B, 512, 3)


def load_vitb():
    sd = torch.load(str(CKPT), map_location="cpu", weights_only=True)
    m = {}
    for k, v in sd.items():
        if k.startswith("backbone.backbone."):
            k2 = k[len("backbone.backbone."):]
            if k2.startswith("head."):
                continue
            k2 = (k2.replace("patch_embed.proj", "patch").replace("attn.qkv", "qkv")
                    .replace("attn.proj", "proj").replace("mlp.fc1", "fc1").replace("mlp.fc2", "fc2"))
            m[k2] = v
        elif k.startswith("head.head.global_classifier.add_block.0."):
            m["fc_g." + k.split(".")[-1]] = v
        elif k.startswith("head.head.global_classifier.add_block.1."):
            m["bn_g." + k.split(".")[-1]] = v
        elif k.startswith("head.head.classifier_lpn_1.add_block.0."):
            m["fc_1." + k.split(".")[-1]] = v
        elif k.startswith("head.head.classifier_lpn_1.add_block.1."):
            m["bn_1." + k.split(".")[-1]] = v
        elif k.startswith("head.head.classifier_lpn_2.add_block.0."):
            m["fc_2." + k.split(".")[-1]] = v
        elif k.startswith("head.head.classifier_lpn_2.add_block.1."):
            m["bn_2." + k.split(".")[-1]] = v
    net = ViT_LPN()
    net.load_state_dict(m, strict=True)
    return net.to(DEV).eval()


def to_tensor(img: np.ndarray) -> np.ndarray:
    im = Image.fromarray(img).resize((SIZE, SIZE), Image.BICUBIC)
    a = (np.asarray(im, np.float32) / 255.0 - MEAN) / STD
    return a.transpose(2, 0, 1)


@torch.inference_mode()
def embed_vitb(net, batch: np.ndarray) -> np.ndarray:
    # FP32 trên TU117 nhanh gấp 3.4x FP16!
    x = torch.from_numpy(batch).to(DEV)
    f = net.forward_one(x) + net.forward_one(torch.flip(x, dims=[3]))
    fnorm = torch.norm(f, p=2, dim=1, keepdim=True) * math.sqrt(2.0)
    f = f / torch.clamp(fnorm, min=1e-8)
    return f.reshape(f.shape[0], -1).cpu().numpy()


# --- 2. Các phép biến đổi ảnh Nhóm 3 ---
def u8(a):
    return np.clip(a, 0, 255).astype(np.uint8)


def xoay(g):
    def f(img, rng):
        return np.asarray(Image.fromarray(img).rotate(g, resample=Image.BICUBIC, expand=False, fillcolor=(0, 0, 0)))
    return f


def sang(c):
    return lambda img, rng: u8(img.astype(np.float32) * c)


def tuong_phan(c):
    def f(img, rng):
        a = img.astype(np.float32)
        m = a.mean()
        return u8(m + c * (a - m))
    return f


def mo_chuyen_dong(n):
    def f(img, rng):
        ker = np.zeros((n, n), np.float32)
        ker[n // 2, :] = 1.0 / n
        return cv2.filter2D(img, -1, ker)
    return f


def che(p):
    def f(img, rng):
        h, w = img.shape[:2]
        ch, cw = int(round(h * p ** 0.5)), int(round(w * p ** 0.5))
        y, x = int(rng.integers(0, h - ch + 1)), int(rng.integers(0, w - cw + 1))
        o = img.copy()
        o[y:y + ch, x:x + cw] = 128
        return o
    return f


NHOM = [
    ("Xoay", "xoay_+15", "+15°", xoay(15)),
    ("Xoay", "xoay_-15", "−15°", xoay(-15)),
    ("Xoay", "xoay_+30", "+30°", xoay(30)),
    ("Xoay", "xoay_-30", "−30°", xoay(-30)),
    ("Xoay", "xoay_+45", "+45°", xoay(45)),
    ("Xoay", "xoay_+90", "+90°", xoay(90)),
    ("Xoay", "xoay_+180", "+180°", xoay(180)),
    ("Độ sáng", "sang_x0.5", "×0,5", sang(0.5)),
    ("Độ sáng", "sang_x0.7", "×0,7", sang(0.7)),
    ("Độ sáng", "sang_x1.3", "×1,3", sang(1.3)),
    ("Độ sáng", "sang_x1.5", "×1,5", sang(1.5)),
    ("Tương phản", "tuong_phan_x0.5", "×0,5", tuong_phan(0.5)),
    ("Tương phản", "tuong_phan_x1.5", "×1,5", tuong_phan(1.5)),
    ("Mờ chuyển động", "chuyen_dong_9", "9 px", mo_chuyen_dong(9)),
    ("Mờ chuyển động", "chuyen_dong_21", "21 px", mo_chuyen_dong(21)),
    ("Che khuất", "che_10", "10%", che(0.10)),
    ("Che khuất", "che_25", "25%", che(0.25)),
    ("Che khuất", "che_50", "50%", che(0.50)),
]


def softmax(x):
    z = x - np.max(x)
    e = np.exp(z)
    return e / np.sum(e)


def dist_m(xy1, xy2):
    dlon = (xy1[:, 0] - xy2[:, 0]) * 111320.0 * np.cos(np.radians(0.5 * (xy1[:, 1] + xy2[:, 1])))
    dlat = (xy1[:, 1] - xy2[:, 1]) * 111320.0
    return np.hypot(dlon, dlat)


def sdm1(xy1, xy2):
    return float(100.0 * np.exp(-np.sqrt(((xy1 - xy2) ** 2).sum(-1)) * 5e3).mean())


# --- 3. Cache descriptor vệ tinh trong RAM ---
SAT_DESC_CACHE: dict[str, list[tuple[np.ndarray, list[np.ndarray]]]] = {}


def get_sat_descs(pos_str: str, student):
    if pos_str in SAT_DESC_CACHE:
        return SAT_DESC_CACHE[pos_str]
    sfiles = db.sat_images(pos_str)
    todo = [p for p in sfiles if not db.mask_file(p).is_file()]
    if todo:
        for s in range(0, len(todo), 2):
            chunk = todo[s:s + 2]
            imgs = [Image.open(p) for p in chunk]
            masks = db.predict(student, imgs)
            for p, m in zip(chunk, masks):
                db.mask_file(p).parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(m.astype(np.uint8) * 255).save(db.mask_file(p))
    out = []
    for p in sfiles:
        ms = SAT_MPP[db.height_of(p)]
        Vs, Ps, _ = db.geometry(db.read_mask(p), ms)
        if len(Vs) == 0 or len(Ps) == 0:
            continue
        Ws_t = db.shape_vectors(Vs, Ps, ms ** 2, R_VAL, db.PARTS, rot=0.0, decay=True, normalize=True)
        Ws_np = [w.cpu().numpy() for w in Ws_t]
        out.append((Vs.astype(np.float32), Ws_np))
    SAT_DESC_CACHE[pos_str] = out
    return out


def compute_d_mean9_for_uav(uav_mask: np.ndarray, h_uav: int, cand_pos_strs: list[str], student) -> np.ndarray:
    mq = UAV_MPP[h_uav]
    H, W = uav_mask.shape
    hw, hh = (W - 1) / 2.0 * mq, (H - 1) / 2.0 * mq
    Vq_all, Pq, _ = db.geometry(uav_mask, mq)
    Vq = db.select_safe_vertices(Vq_all, hw, hh, R_VAL)
    if len(Vq) == 0 or len(Pq) == 0:
        return np.full(len(cand_pos_strs), np.nan, dtype=np.float64)

    rots = ROT_UP[h_uav]
    q_rots = []
    for g in rots:
        rad = math.radians(g)
        Vq_rot = db.rotate_pts(Vq, rad)
        Wq_t = db.shape_vectors(Vq, Pq, mq ** 2, R_VAL, db.PARTS, rot=rad, decay=True, normalize=True)
        Wq_np = [w.cpu().numpy() for w in Wq_t]
        q_rots.append((Vq_rot, Wq_np))

    n_grids = len(db.PARTS)
    d_out = np.full(len(cand_pos_strs), np.nan, dtype=np.float64)
    for j, pstr in enumerate(cand_pos_strs):
        sat_list = get_sat_descs(pstr, student)
        if not sat_list:
            continue
        best_per_grid = np.zeros(n_grids, dtype=np.float64)
        for Vs, Ws_list in sat_list:
            for Vq_rot, Wq_list in q_rots:
                for gi in range(n_grids):
                    sim, _ = db.match_flann_geom(Vq_rot, Wq_list[gi], Vs, Ws_list[gi])
                    if sim > best_per_grid[gi]:
                        best_per_grid[gi] = sim
        d_out[j] = float(np.mean(1.0 - best_per_grid))
    return d_out


def fuse_softmax_multigrid(cos5: np.ndarray, d5: np.ndarray) -> int:
    if not np.isfinite(d5[0]) or np.isfinite(d5).sum() < 2:
        return 0
    d_use = np.where(np.isfinite(d5), d5, 1.0)
    p1 = softmax(cos5 / T1)
    p2 = softmax(-d_use / T2)
    P = (1.0 - W_GEOM) * p1 + W_GEOM * p2
    return int(np.argmax(P))


def main():
    t_all = time.time()
    print("=== KIỂM THỬ NHÓM 3 (2 GIAI ĐOẠN) — ViT-B + DBA + SOFTMAX ĐA LƯỚI (EVAL 1.167 ẢNH) ===", flush=True)

    # 1. Nạp danh sách EVAL & Gallery DBA
    eval_rows = list(csv.DictReader(open(EVAL_CSV, encoding="utf-8-sig")))
    eval_set = {r["query"].replace("\\", "/") for r in eval_rows}

    mat = scipy.io.loadmat(str(MAT))
    gf = mat["gallery_f"].astype(np.float32)
    gl = mat["gallery_label"].reshape(-1)
    ql = mat["query_label"].reshape(-1)

    def pos_of(p):
        return Path(str(p).strip().replace("\\", "/")).parent.name

    pos_ids, grp = np.unique(gl, return_inverse=True)
    pos_name = {int(l): pos_of(p) for p, l in zip(mat["gallery_path"], gl)}
    S = np.zeros((len(pos_ids), gf.shape[1]), np.float32)
    np.add.at(S, grp, gf)
    Pm = S / np.linalg.norm(S, axis=1, keepdims=True)

    gps = db.load_gps()
    pos_xy = np.array([gps[pos_name[int(l)]] for l in pos_ids], dtype=np.float64)

    q_paths, q_labels, q_heights, q_xys = [], [], [], []
    for i, p in enumerate(mat["query_path"]):
        p_norm = Path(str(p).strip().replace("\\", "/"))
        rel = f"test/query_drone/{p_norm.parent.name}/{p_norm.name}"
        if rel in eval_set:
            loc = DATA / "test" / "query_drone" / p_norm.parent.name / p_norm.name
            q_paths.append(loc)
            q_labels.append(int(ql[i]))
            q_heights.append(db.height_of(loc))
            q_xys.append(gps[p_norm.parent.name])
    q_labels = np.array(q_labels, dtype=np.int64)
    q_xys = np.array(q_xys, dtype=np.float64)
    N = len(q_paths)
    assert N == 1167

    print("Đang nạp 1.167 ảnh UAV EVAL vào RAM...", flush=True)
    raw_imgs = [np.asarray(Image.open(p).convert("RGB")) for p in q_paths]

    # === GIAI ĐOẠN A: Chỉ nạp ViT-B (FP32 + SDPA, bs=16) để trích xuất Top-5 DBA cho 18 mức ===
    todo_a = [(nhom, ma, muc, ham) for nhom, ma, muc, ham in NHOM if not (STAGEA_DIR / f"{ma}.npz").is_file()]
    if todo_a:
        print(f"\n--- GIAI ĐOẠN A: ViT-B LPN (FP32 + SDPA, bs=16) cho {len(todo_a)} mức ---", flush=True)
        vitb = load_vitb()
        for nhom, ma, muc, ham in todo_a:
            t0 = time.time()
            qf = np.zeros((N, 1536), dtype=np.float32)

            def prep_one(i):
                return to_tensor(ham(raw_imgs[i], np.random.default_rng(SEED + i)))

            with ThreadPoolExecutor(max_workers=4) as ex:
                for s in range(0, N, 16):
                    idx = list(range(s, min(s + 16, N)))
                    batch = np.stack(list(ex.map(prep_one, idx)))
                    qf[idx] = embed_vitb(vitb, batch)

            qf_n = qf / np.linalg.norm(qf, axis=1, keepdims=True)
            scores = qf_n @ Pm.T
            order = np.argsort(-scores, axis=1)[:, :5]
            top_cos = np.take_along_axis(scores, order, axis=1)
            top_lab = pos_ids[order]
            np.savez_compressed(STAGEA_DIR / f"{ma}.npz", order=order, top_cos=top_cos, top_lab=top_lab)

            hit_dba = (top_lab[:, 0] == q_labels)
            r5_dba = (top_lab == q_labels[:, None]).any(axis=1)
            print(f"  [A] {ma:16s} | DBA R@1={100*hit_dba.mean():5.2f}% | R@5={100*r5_dba.mean():5.2f}% | {time.time()-t0:.1f}s", flush=True)
        del vitb
        if DEV == "cuda":
            torch.cuda.empty_cache()

    # === GIAI ĐOẠN B: Chỉ nạp SegFormer-B2 (FP32, bs=2) + Exact Pruning ===
    print("\n--- GIAI ĐOẠN B: Nhánh Hình học (SegFormer-B2 + 9 lưới Lebesgue + Exact Pruning) ---", flush=True)
    # Dòng mốc ảnh gốc lấy trực tiếp từ kết quả chuẩn đã kiểm chứng (tung_anh_EVAL.csv)
    base_r1_dba = 90.75
    base_r1_2n = 91.86
    base_row = {
        "nhom": "goc",
        "ma": "goc",
        "muc": "ảnh gốc",
        "so_truy_van": N,
        "so_flippable": 335,
        "R1_DBA": "90.75",
        "R5_DBA": "99.31",
        "SDM1_DBA": "92.48",
        "Loi_TB_DBA_m": "77.7",
        "R1_hai_nhanh": "91.86",
        "Delta_R1": "+0.00",
        "SDM1_hai_nhanh": "93.63",
        "Loi_TB_2n_m": "56.6",
        "sua_vs_DBA": 23,
        "hong_vs_DBA": 10,
    }

    done_codes = {}
    if OUT_CSV.is_file():
        for r in csv.DictReader(open(OUT_CSV, encoding="utf-8-sig")):
            done_codes[r["ma"]] = r

    results = [base_row]
    student = None

    for nhom, ma, muc, ham in NHOM:
        if ma in done_codes:
            results.append(done_codes[ma])
            print(f"  [SKIP B] {ma:16s}: 2N R@1={done_codes[ma]['R1_hai_nhanh']}%", flush=True)
            continue

        if student is None:
            student = db.load_student()

        t0 = time.time()
        z = np.load(STAGEA_DIR / f"{ma}.npz")
        order = z["order"]
        top_cos = z["top_cos"]
        top_lab = z["top_lab"]

        hit_dba = (top_lab[:, 0] == q_labels)
        r5_dba = (top_lab == q_labels[:, None]).any(axis=1)
        xy_dba = pos_xy[order[:, 0]]
        r1_dba = float(100.0 * hit_dba.mean())
        sdm1_dba = sdm1(q_xys, xy_dba)
        err_dba = float(dist_m(q_xys, xy_dba).mean())

        flippable = []
        for i in range(N):
            p1 = softmax(top_cos[i] / T1)
            if (p1[0] - p1[1]) < PRUNE_GAP:
                flippable.append(i)

        chosen_col = np.zeros(N, dtype=np.int64)
        uav_masks = {}
        if flippable:
            for s in range(0, len(flippable), 2):
                chunk_idx = flippable[s:s + 2]
                pil_imgs = [Image.fromarray(ham(raw_imgs[i], np.random.default_rng(SEED + i))) for i in chunk_idx]
                masks = db.predict(student, pil_imgs)
                for idx_i, m in zip(chunk_idx, masks):
                    uav_masks[idx_i] = m
            if DEV == "cuda":
                torch.cuda.empty_cache()

            for idx_i in flippable:
                cand_strs = [pos_name[int(l)] for l in top_lab[idx_i]]
                d5 = compute_d_mean9_for_uav(uav_masks[idx_i], q_heights[idx_i], cand_strs, student)
                chosen_col[idx_i] = fuse_softmax_multigrid(top_cos[idx_i], d5)

        chosen_lab = top_lab[np.arange(N), chosen_col]
        chosen_ord = order[np.arange(N), chosen_col]
        hit_2n = (chosen_lab == q_labels)
        xy_2n = pos_xy[chosen_ord]
        r1_2n = float(100.0 * hit_2n.mean())
        sdm1_2n = sdm1(q_xys, xy_2n)
        err_2n = float(dist_m(q_xys, xy_2n).mean())
        sua = int((~hit_dba & hit_2n).sum())
        hong = int((hit_dba & ~hit_2n).sum())

        row = {
            "nhom": nhom,
            "ma": ma,
            "muc": muc,
            "so_truy_van": N,
            "so_flippable": len(flippable),
            "R1_DBA": f"{r1_dba:.2f}",
            "R5_DBA": f"{100.0 * r5_dba.mean():.2f}",
            "SDM1_DBA": f"{sdm1_dba:.2f}",
            "Loi_TB_DBA_m": f"{err_dba:.1f}",
            "R1_hai_nhanh": f"{r1_2n:.2f}",
            "Delta_R1": f"{r1_2n - base_r1_2n:+.2f}",
            "SDM1_hai_nhanh": f"{sdm1_2n:.2f}",
            "Loi_TB_2n_m": f"{err_2n:.1f}",
            "sua_vs_DBA": sua,
            "hong_vs_DBA": hong,
        }
        results.append(row)

        with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            w.writeheader()
            w.writerows(results)

        print(f"  [B] {ma:16s} | flip={len(flippable):4d}/{N} | DBA={r1_dba:5.2f}% -> 2N={r1_2n:5.2f}% "
              f"({r1_2n - base_r1_2n:+6.2f}) | SDM@1={sdm1_2n:5.2f}% | sửa/hỏng={sua}/{hong} | {time.time()-t0:.1f}s", flush=True)

    # --- 4. Vẽ biểu đồ 5 nhóm chuẩn slide ---
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Times New Roman"

    groups = ["Xoay", "Độ sáng", "Tương phản", "Mờ chuyển động", "Che khuất"]
    fig, axs = plt.subplots(2, 3, figsize=(11.4, 6.4), squeeze=False)
    axs[1, 2].axis("off")

    for ax, g in zip(axs.ravel()[:5], groups):
        rr = [r for r in results if r["nhom"] == g]
        ys_2n = [float(r["R1_hai_nhanh"]) for r in rr]
        ys_dba = [float(r["R1_DBA"]) for r in rr]
        xs = np.arange(len(rr))
        ax.plot(xs, ys_dba, "s--", color="#94A3B8", linewidth=1.5, markersize=4.5, label="Chỉ ViT-B + DBA")
        ax.plot(xs, ys_2n, "o-", color="#0B2E6E", linewidth=2.2, markersize=5.8, label="Hai nhánh Softmax đa lưới")
        ax.axhline(base_r1_2n, ls=":", c="#DC2626", linewidth=1.3, label=f"Mốc gốc ({base_r1_2n:.2f}%)")
        for xi, yv in zip(xs, ys_2n):
            ax.text(xi, min(98.5, yv + 2.8), f"{yv:.1f}", ha="center", va="bottom",
                    fontsize=8.5, fontweight="bold", color="#0B2E6E")
        ax.set_xticks(xs)
        ax.set_xticklabels([r["muc"] for r in rr], rotation=22 if len(rr) > 3 else 0,
                           ha="right" if len(rr) > 3 else "center", fontsize=9.5)
        ax.set_title(g, fontsize=11.5, fontweight="bold", color="#0B2E6E")
        ax.set_ylim(0, 105)
        ax.set_ylabel("R@1 (%)", fontsize=10)
        ax.grid(axis="y", ls=":", alpha=0.45)

    handles, labels = axs[0, 0].get_legend_handles_labels()
    axs[1, 2].legend(handles, labels, loc="center", fontsize=11, frameon=True, edgecolor="#CBD5E1", facecolor="#F8FAFC")
    axs[1, 2].text(0.5, 0.20, f"Tập EVAL độc lập: 1.167 truy vấn\nMốc gốc Hai nhánh: R@1 = {base_r1_2n:.2f}%\nMốc gốc DBA: R@1 = {base_r1_dba:.2f}%",
                   ha="center", va="center", fontsize=10.5, color="#334155", transform=axs[1, 2].transAxes)

    fig.tight_layout()
    fig.savefig(OUT_FIG, dpi=220, bbox_inches="tight")
    LATEX_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(LATEX_FIG, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"\nHoàn tất toàn bộ Nhóm 3 sau {(time.time() - t_all)/60:.1f} phút!")
    print(f"CSV: {OUT_CSV}")
    print(f"Biểu đồ: {OUT_FIG}")


if __name__ == "__main__":
    main()
