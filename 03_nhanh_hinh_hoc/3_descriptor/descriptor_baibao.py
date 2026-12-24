# Thư viện hàm của nhánh hình học (vector hình dạng Lebesgue).
# File này chỉ chứa hàm và hằng số. Các bước chạy nằm trong notebook descriptor_baibao.ipynb cùng thư mục.
from __future__ import annotations

import csv
import json
import math
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
DATA = PROJECT / "01_du_lieu" / "DATASET"
MAT = PROJECT / "02_nhanh_hoc_sau" / "ket_qua" / "pytorch_result_1.mat"
WEIGHTS = PROJECT / "03_nhanh_hinh_hoc" / "2_mask" / "2_chung_cat_segformer" / "segformer_distill"
TI_LE = PROJECT / "03_nhanh_hinh_hoc" / "1_ti_le_goc" / "ti_le.txt"
OUT = HERE / "ket_qua"
CACHE = HERE / "cache_mask"

THRESHOLD = 0.5
DP_M = 1.0
TOPN = 5
SEED = 0
EPS_M = 5.0
KNN_FLANN = 3
N_CHON, K_CHON = 5, 5
CAU_HINH_CHINH = "n=%d,k=%d" % (N_CHON, K_CHON)
CFGS = [(n, n, 2 ** k, "n=%d,k=%d" % (n, k)) for n in (3, 4, 5) for k in (3, 4, 5)]
PARTS = [(nr, nt) for _, nr, nt, _ in CFGS]
DEV = "cuda" if torch.cuda.is_available() else "cpu"
T0 = time.time()


def tg():
    return "[%.1f phút]" % ((time.time() - T0) / 60)


def height_of(p: Path) -> int:
    return int(re.search(r"H(\d+)", p.name).group(1))


def load_student():
    from transformers import AutoModelForSemanticSegmentation
    model = AutoModelForSemanticSegmentation.from_pretrained(str(WEIGHTS), use_safetensors=True).to(DEV).eval()
    cfg = json.loads((WEIGHTS / "preprocessor_config.json").read_text(encoding="utf-8"))
    mean = torch.tensor(cfg["image_mean"]).view(1, 3, 1, 1).to(DEV)
    std = torch.tensor(cfg["image_std"]).view(1, 3, 1, 1).to(DEV)
    return model, mean, std


def out_size(img: Image.Image):
    W, H = img.size
    s = 512 / max(W, H)
    return round(H * s), round(W * s)


@torch.inference_mode()
def predict(student, imgs: list[Image.Image]) -> list[np.ndarray]:
    model, mean, std = student
    x = torch.stack([torch.from_numpy(np.asarray(im.convert("RGB").resize((512, 512), Image.Resampling.BICUBIC),
                                                 np.float32) / 255.0).permute(2, 0, 1) for im in imgs]).to(DEV)
    x = (x - mean) / std
    # Chạy FP32 để tránh lỗi NaN khi bật FP16 autocast trên GTX 1650 (TU117) với SegFormer-B2
    logits = model(pixel_values=x).logits.float()
    outs = []
    for lg, im in zip(logits, imgs):
        p = torch.nn.functional.interpolate(lg[None], size=out_size(im), mode="bilinear", align_corners=False).softmax(1)[0, 1]
        outs.append((p >= THRESHOLD).cpu().numpy())
    return outs


def mask_file(p: Path) -> Path:
    return CACHE / p.relative_to(DATA).with_suffix(".png")


def make_masks(paths: list[Path], bs: int):
    todo = [p for p in paths if not mask_file(p).is_file()]
    print(tg(), "Cần mask %d ảnh, đã có sẵn %d, phải tô %d" % (len(paths), len(paths) - len(todo), len(todo)))
    if not todo:
        return
    student = load_student()
    print("Mô hình trò:", WEIGHTS, "| thiết bị:", DEV)
    for s in range(0, len(todo), bs):
        chunk = todo[s:s + bs]
        for p, m in zip(chunk, predict(student, [Image.open(p) for p in chunk])):
            mask_file(p).parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(m.astype(np.uint8) * 255).save(mask_file(p))
        if (s // bs) % 100 == 0:
            print(tg(), "đã tô", min(s + bs, len(todo)), "/", len(todo))


def read_mask(p: Path) -> np.ndarray:
    return np.asarray(Image.open(mask_file(p))) > 127


def to_metres(xy_px, shape, mpp):
    H, W = shape
    xy = np.asarray(xy_px, np.float64).reshape(-1, 2)
    return np.stack([(xy[:, 0] - (W - 1) / 2) * mpp, -(xy[:, 1] - (H - 1) / 2) * mpp], 1)


def geometry(mask: np.ndarray, mpp: float):
    import cv2
    from shapely.geometry import Polygon
    H, W = mask.shape
    cs, hier = cv2.findContours(mask.astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return np.zeros((0, 2)), np.zeros((0, 2)), []
    hier = hier[0]
    depth = []
    for i in range(len(cs)):
        d, j = 0, hier[i][3]
        while j >= 0:
            d, j = d + 1, hier[j][3]
        depth.append(d)
    simp = [cv2.approxPolyDP(c, DP_M / mpp, True).reshape(-1, 2) for c in cs]
    keep = [len(s) >= 3 for s in simp]
    omega = np.zeros((H, W), np.uint8)
    for i in sorted(range(len(cs)), key=lambda i: depth[i]):
        if keep[i]:
            cv2.fillPoly(omega, [simp[i].astype(np.int32)], 1 if depth[i] % 2 == 0 else 0)
    r, c = np.nonzero(omega)
    P = to_metres(np.stack([c, r], 1), (H, W), mpp)
    V = np.concatenate([simp[i] for i in range(len(cs)) if keep[i]]) if any(keep) else np.zeros((0, 2))
    if len(V):
        V = np.unique(V, axis=0)
        inside = (V[:, 0] > 0) & (V[:, 0] < W - 1) & (V[:, 1] > 0) & (V[:, 1] < H - 1)
        V = to_metres(V[inside], (H, W), mpp)
    polys = []
    for i in range(len(cs)):
        if keep[i] and depth[i] % 2 == 0:
            holes = [to_metres(simp[j], (H, W), mpp) for j in range(len(cs))
                     if keep[j] and hier[j][3] == i]
            g = Polygon(to_metres(simp[i], (H, W), mpp), holes).buffer(0)
            if not g.is_empty:
                polys.append(g)
    return V, P, polys


def min_distance(polys):
    from shapely import STRtree
    if len(polys) < 2:
        return float("nan"), None
    idx, dist = STRtree(polys).query_nearest(polys, exclusive=True, return_distance=True)
    k = int(np.argmin(dist))
    return float(dist[k]), (int(idx[0, k]), int(idx[1, k]))


def x_star(V):
    return None if len(V) == 0 else V[np.argmin(np.hypot(V[:, 0], V[:, 1]))]


def select_safe_vertices(V, hw, hh, R):
    """Chọn tất cả đỉnh x* thoả điều kiện B(x*, R) ⊂ Ω_UAV (Example 4.1 & Theorem 5.4)."""
    if len(V) == 0:
        return np.zeros((0, 2), np.float32)
    ok = (np.abs(V[:, 0]) <= hw - R) & (np.abs(V[:, 1]) <= hh - R)
    return V[ok] if ok.any() else x_star(V)[None]


def rotate_pts(V, rot_rad):
    c, s = math.cos(rot_rad), math.sin(rot_rad)
    return np.stack([V[:, 0] * c - V[:, 1] * s, V[:, 0] * s + V[:, 1] * c], axis=1).astype(np.float32)


def shape_vectors(V, P, area, R, parts, rot=0.0, decay=True, normalize=True, chunk=128):
    M = len(V)
    outs = [torch.zeros(M * nr * nt, dtype=torch.float32, device=DEV) for nr, nt in parts]
    if M == 0 or len(P) == 0:
        return [o.view(M, -1) for o in outs]
    Vt = torch.as_tensor(V, dtype=torch.float32, device=DEV)
    Pt = torch.as_tensor(P, dtype=torch.float32, device=DEV)
    order = torch.argsort(torch.floor(Vt[:, 1] / R) * 1e6 + torch.floor(Vt[:, 0] / R))
    two_pi = 2 * math.pi
    for s in range(0, M, chunk):
        idx = order[s:s + chunk]
        v = Vt[idx]
        lo, hi = v.min(0).values - R, v.max(0).values + R
        p = Pt[((Pt >= lo) & (Pt <= hi)).all(1)]
        if len(p) == 0:
            continue
        d = p[None] - v[:, None]
        r = torch.sqrt((d * d).sum(-1))
        b, j = (r < R).nonzero(as_tuple=True)
        if len(b) == 0:
            continue
        rr = r[b, j]
        th = torch.remainder(torch.atan2(d[b, j, 1], d[b, j, 0]) + rot, two_pi)
        w = (torch.clamp(1.0 - rr / R, min=0.0) * float(area)) if decay else torch.full_like(rr, float(area))
        row = idx[b]
        for c, (nr, nt) in enumerate(parts):
            k = torch.clamp((rr * nr / R).long(), max=nr - 1)
            jj = torch.clamp((th * nt / two_pi).long(), max=nt - 1)
            outs[c].index_add_(0, row * (nr * nt) + k * nt + jj, w)
    res = [o.view(M, -1) for o in outs]
    if normalize:
        res = [m / torch.clamp(torch.linalg.norm(m, dim=1, keepdim=True), min=1e-8) for m in res]
    return res


def match_flann_geom(Vq_rot, Wq, Vs, Ws, eps=EPS_M, knn=KNN_FLANN):
    """Khớp tập nhiều đỉnh bằng tìm láng giềng gần nhất (FLANN / L2 chuẩn hoá) + kiểm tra nhất quán vị trí Δt."""
    m, k = len(Vq_rot), len(Vs)
    if m == 0 or k == 0:
        return 0.0, None
    sim_mat = Wq @ Ws.T
    k_use = min(knn, k)
    if k > k_use:
        top_j = np.argpartition(-sim_mat, k_use - 1, axis=1)[:, :k_use]
    else:
        top_j = np.broadcast_to(np.arange(k)[None, :], (m, k))
    q_idx = np.repeat(np.arange(m), k_use)
    s_idx = top_j.ravel()
    hyps = Vs[s_idx] - Vq_rot[q_idx]
    if len(hyps) == 0:
        return 0.0, None
    eps2 = eps * eps
    best_sim, best_dt = 0.0, None
    step = max(1, 200000 // max(1, m * k))
    for st in range(0, len(hyps), step):
        hb = hyps[st:st + step]
        q_sh = Vq_rot[None, :, :] + hb[:, None, :]
        diff = q_sh[:, :, None, :] - Vs[None, None, :, :]
        dist2 = (diff * diff).sum(-1)
        masked = np.where(dist2 <= eps2, sim_mat[None, :, :], 0.0)
        sc = masked.max(axis=2).mean(axis=1)
        bi = int(np.argmax(sc))
        if float(sc[bi]) > best_sim:
            best_sim = float(sc[bi])
            best_dt = hb[bi]
    return best_sim, best_dt


def load_dba():
    import scipy.io
    r = scipy.io.loadmat(str(MAT))
    qf, gf = r["query_f"].astype(np.float32), r["gallery_f"].astype(np.float32)
    ql, gl = r["query_label"].reshape(-1), r["gallery_label"].reshape(-1)

    def pos_of(p):
        return Path(str(p).strip().replace("\\", "/")).parent.name

    pos_ids, grp = np.unique(gl, return_inverse=True)
    pos_name = {int(l): pos_of(p) for p, l in zip(r["gallery_path"], gl)}
    S = np.zeros((len(pos_ids), gf.shape[1]), np.float32)
    np.add.at(S, grp, gf)
    Pm = S / np.linalg.norm(S, axis=1, keepdims=True)
    score = qf @ Pm.T
    order = np.argsort(-score, axis=1)[:, :TOPN]
    top_cos = np.take_along_axis(score, order, 1)
    top_lab = pos_ids[order]
    gt_col = np.array([int(np.where(row == g)[0][0]) if g in row else -1 for row, g in zip(top_lab, ql)])
    print("DBA: R@1 = %.2f (phải là 91.16) | Top-5 chứa vị trí đúng = %.2f (phải là 99.40)"
          % (100 * (gt_col == 0).mean(), 100 * (gt_col >= 0).mean()))
    Q = []
    for i, p in enumerate(r["query_path"]):
        p = Path(str(p).strip().replace("\\", "/"))
        loc = DATA / "test" / "query_drone" / p.parent.name / p.name
        assert loc.is_file(), "Không thấy ảnh UAV %s" % loc
        Q.append(dict(path=loc, h=height_of(loc), pos=p.parent.name, cand=[int(x) for x in top_lab[i]],
                      cos=[float(x) for x in top_cos[i]], gt=int(gt_col[i])))
    return Q, pos_name


def load_gps():
    gps = {}
    for line in (DATA / "Dense_GPS_ALL.txt").read_text(encoding="utf-8").splitlines():
        s = line.split()
        if len(s) >= 3:
            gps[Path(s[0]).parent.name] = (float(s[1].split("E")[-1]), float(s[2].split("N")[-1]))
    return gps


def sat_images(pos: str):
    return sorted((DATA / "test" / "gallery_satellite" / pos).glob("*.tif"))


def show(ax, p, mpp, title):
    import matplotlib.pyplot as plt
    m = read_mask(p)
    H, W = m.shape
    img = np.asarray(Image.open(p).convert("RGB").resize((W, H), Image.Resampling.BILINEAR)).copy()
    img[m] = (0.5 * img[m] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
    ax.imshow(img, extent=[-(W - 1) / 2 * mpp, (W - 1) / 2 * mpp, -(H - 1) / 2 * mpp, (H - 1) / 2 * mpp])
    ax.set_title(title, fontsize=8)
    ax.set_xlabel("m")
    ax.set_aspect("equal")


def draw_R(best, SAT_MPP):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d, s, (g1, g2) = best
    fig, ax = plt.subplots(figsize=(7, 7))
    show(ax, s, SAT_MPP[height_of(s)], "Cặp công trình gần nhau nhất: %s\nkhoảng cách = %.3f m" % (s.relative_to(DATA), d))
    for g, col in ((g1, "yellow"), (g2, "cyan")):
        for part in getattr(g, "geoms", [g]):
            x, y = part.exterior.xy
            ax.plot(x, y, color=col, lw=1.5)
    plt.tight_layout()
    plt.savefig(OUT / "hinh_R.png", dpi=130)
    plt.close(fig)


def draw_examples(Q, pos_name, D, H, BASE, R, part, UAV_MPP, SAT_MPP, ROT, n_fig):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    nr, nt = part
    ids = [i for i in range(len(Q)) if H[i] and not BASE[i]] + [i for i in range(len(Q)) if H[i] and BASE[i] and np.isfinite(D[i]).all()]
    ids = ids[:n_fig]
    if not ids:
        return

    def grid(ax, x0, y0, rot=0.0):
        t = np.linspace(0, 2 * np.pi, 200)
        for k in range(1, nr + 1):
            ax.plot(x0 + k * R / nr * np.cos(t), y0 + k * R / nr * np.sin(t), "c-", lw=0.7)
        for j in range(nt):
            a_ = 2 * np.pi * j / nt - rot
            ax.plot([x0, x0 + R * np.cos(a_)], [y0, y0 + R * np.sin(a_)], "c-", lw=0.4)

    pair_cols = 2 if len(ids) >= 2 else 1
    nrows = math.ceil(len(ids) / pair_cols)
    if pair_cols == 2:
        fig = plt.figure(figsize=(16.5, 4.1 * nrows))
        gs = GridSpec(nrows, 5, figure=fig, width_ratios=[1, 1, 0.14, 1, 1], wspace=0.18, hspace=0.28)
    else:
        fig = plt.figure(figsize=(8.2, 4.1 * nrows))
        gs = GridSpec(nrows, 2, figure=fig, wspace=0.18, hspace=0.28)

    for idx, i in enumerate(ids):
        r_ = idx // pair_cols
        c0 = (idx % pair_cols) * 3 if pair_cols == 2 else 0
        ax_uav = fig.add_subplot(gs[r_, c0])
        ax_sat = fig.add_subplot(gs[r_, c0 + 1])

        q = Q[i]
        mq = UAV_MPP[q["h"]]
        V, P, _ = geometry(read_mask(q["path"]), mq)
        xs = x_star(V)
        Wq = torch.cat([shape_vectors(xs[None], P, mq ** 2, R, [part], rot=math.radians(g))[0] for g in ROT[q["h"]]])
        best = None
        for s in sat_images(pos_name[q["cand"][q["gt"]]]):
            ms = SAT_MPP[height_of(s)]
            Vs, Ps, _ = geometry(read_mask(s), ms)
            if len(Vs) == 0:
                continue
            Ws = shape_vectors(Vs, Ps, ms ** 2, R, [part])[0]
            dd = torch.cdist(Wq, Ws)
            if best is None or float(dd.min()) < best[0]:
                ih, iv = np.unravel_index(int(dd.argmin()), dd.shape)
                best = (float(dd.min()), s, ms, Vs[iv], ih)
        if best is None:
            continue
        v, s, ms, xv, ih = best
        g = ROT[q["h"]][ih]
        show(ax_uav, q["path"], mq, "UAV %s (H%d) | xoay %.1f°\nDBA %s, hình học %s"
             % (q["pos"], q["h"], g, "đúng" if BASE[i] else "sai", "đúng" if H[i] else "sai"))
        ax_uav.title.set_fontsize(9.5)
        ax_uav.plot(0, 0, "y+", ms=12, mew=2)
        ax_uav.plot(*xs, "w*", ms=11, mec="k")
        grid(ax_uav, xs[0], xs[1], math.radians(g))
        show(ax_sat, s, ms, "Vệ tinh đúng %s\n‖ΔW‖ = %.2f m²" % (s.parent.name + "/" + s.name, v))
        ax_sat.title.set_fontsize(9.5)
        ax_sat.plot(*xv, "w*", ms=11, mec="k")
        grid(ax_sat, xv[0], xv[1])
    plt.savefig(OUT / "hinh_descriptor.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

