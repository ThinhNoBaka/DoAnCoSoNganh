# Thư viện hàm của bộ kiểm thử: đọc dữ liệu, tính chỉ số, dựng lại mạng ViT-S, các phép biến đổi ảnh.
# File này chỉ chứa hàm và hằng số. Các bước chạy nằm trong kiem_thu_hai_nhanh.ipynb
# và dinh_vi_mot_anh.ipynb cùng thư mục.
from __future__ import annotations

import csv
import io
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
DATA = PROJECT / "01_du_lieu" / "DATASET"
VITS = PROJECT / "02_nhanh_hoc_sau"
DESC = PROJECT / "03_nhanh_hinh_hoc" / "3_descriptor"
MAT = VITS / "ket_qua" / "pytorch_result_1.mat"
CKPT = VITS / "mo_hinh" / "net_119.zip"
TOP10 = VITS / "ket_qua" / "top10_vi_tri_dba.csv"
TOP5 = DESC / "ket_qua" / "bang_khoang_cach_top5.csv"
MASK = DESC / "cache_mask" / "test" / "query_drone"
OUT = HERE / "ket_qua"
CACHE = OUT / "dac_trung_nhom_3"
GHEP = PROJECT / "03_nhanh_hinh_hoc" / "4_ghep_theo_nguong" / "ket_qua"
SEED = 0
N_BOOT = 1000
HEIGHTS = (80, 90, 100)
SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def khoa(p: str) -> str:
    parts = str(p).strip().replace("\\", "/").split("/")
    return "/".join(parts[-2:])


def do_cao(p: str) -> int:
    return int(Path(str(p).strip().replace("\\", "/")).stem.split("_")[0][1:])


def nam_cu(p: str) -> bool:
    return Path(str(p).strip().replace("\\", "/")).stem.endswith("_old")


def vi_tri(p: str) -> str:
    return Path(str(p).strip().replace("\\", "/")).parent.name


def doc_gps():
    gps = {}
    for line in (DATA / "Dense_GPS_ALL.txt").read_text(encoding="utf-8").splitlines():
        s = line.split(" ")
        if len(s) < 3:
            continue
        gps[s[0].split("/")[-2]] = (float(s[1].split("E")[-1]), float(s[2].split("N")[-1]))
    return gps


def met(a, b):
    lon1, lat1 = np.radians(a[..., 0]), np.radians(a[..., 1])
    lon2, lat2 = np.radians(b[..., 0]), np.radians(b[..., 1])
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371008.8 * np.arcsin(np.sqrt(h))


def sdm(q_xy, c_xy, K):
    d = np.sqrt(((c_xy[:, :K] - q_xy[:, None, :]) ** 2).sum(-1))
    m = np.exp(-d * 5e3)
    w = 1 - np.arange(K) / K
    return (m * w).sum(1) / w.sum()


def ap_dong(rank_ok):
    ap = np.zeros(rank_ok.shape[0])
    for i, row in enumerate(rank_ok):
        good = np.flatnonzero(row)
        n = len(good)
        if n == 0:
            continue
        for j, r in enumerate(good):
            prec = (j + 1) / (r + 1)
            old = j / r if r != 0 else 1.0
            ap[i] += (1 / n) * (old + prec) / 2
    return ap


def xep_hang(qf, cf, c_label, c_xy, ql, q_xy, can_ap=False, K=10, chunk=256):
    top = np.zeros((len(qf), K), np.int64)
    ap = np.full(len(qf), np.nan)
    for s in range(0, len(qf), chunk):
        sc = qf[s:s + chunk] @ cf.T
        if can_ap:
            order = np.argsort(-sc, axis=1)
            top[s:s + chunk] = order[:, :K]
            ap[s:s + chunk] = ap_dong(c_label[order] == ql[s:s + chunk, None])
        else:
            part = np.argpartition(-sc, K, axis=1)[:, :K]
            o = np.argsort(-np.take_along_axis(sc, part, 1), axis=1)
            top[s:s + chunk] = np.take_along_axis(part, o, 1)
    ok = c_label[top] == ql[:, None]
    return dict(ok=ok, xy=c_xy[top], ap=ap, q_xy=q_xy)


def dba(gf, gl, g_xy, chon):
    lab, grp = np.unique(gl[chon], return_inverse=True)
    S = np.zeros((len(lab), gf.shape[1]), np.float32)
    np.add.at(S, grp, gf[chon])
    P = S / np.linalg.norm(S, axis=1, keepdims=True)
    xy = np.zeros((len(lab), 2))
    xy[grp] = g_xy[chon]
    return P, lab, xy


def ci_vi_tri(hit, q_pos, rng):
    rng = np.random.default_rng(SEED)
    pos, inv = np.unique(q_pos, return_inverse=True)
    s = np.bincount(inv, weights=hit.astype(float))
    n = np.bincount(inv)
    v = []
    for _ in range(N_BOOT):
        b = rng.integers(0, len(pos), len(pos))
        v.append(100 * s[b].sum() / n[b].sum())
    return np.percentile(v, 2.5), np.percentile(v, 97.5)


def doc_tau():
    # τ đã chọn trên TUNE trong 03_nhanh_hinh_hoc/4_ghep_theo_nguong
    return float(json.loads((GHEP / "ket_qua_ghep_nguong.json").read_text(encoding="utf-8"))["tau"])


def chon_nguong(cos, D, tau):
    # Ghép hai nhánh theo ngưỡng: DBA chắc (c1 - c2 >= tau) thì giữ Top-1;
    # DBA phân vân thì chọn ‖ΔW‖ nhỏ nhất trong nhóm c1 - cj < tau. Top-1 không có W thì giữ Top-1.
    cos, D = np.asarray(cos, float), np.asarray(D, float)
    one = cos.ndim == 1
    cos, D = np.atleast_2d(cos), np.atleast_2d(D)
    c = np.zeros(len(cos), int)
    for i in range(len(cos)):
        if cos[i, 0] - cos[i, 1] >= tau or not np.isfinite(D[i, 0]):
            continue
        nhom = [j for j in range(cos.shape[1]) if cos[i, 0] - cos[i, j] < tau and np.isfinite(D[i, j])]
        c[i] = min(nhom, key=lambda j: D[i, j])
    return int(c[0]) if one else c


def mcnemar(a, b):
    from scipy.stats import binomtest
    hong, sua = int((a & ~b).sum()), int((~a & b).sum())
    p = binomtest(sua, hong + sua, 0.5).pvalue if hong + sua else 1.0
    return sua, hong, p


def dong(ten, hit, q_xy1, c_xy1, q_pos, rng, r5=None, sdm5=None, ap=None, goc=None, them=None):
    lo, hi = ci_vi_tri(hit, q_pos, rng)
    e = met(q_xy1, c_xy1)
    sai = e[~hit]
    d = dict(truong_hop=ten, so_truy_van=int(len(hit)), R1=round(float(100 * hit.mean()), 2),
             R1_KTC95=f"[{lo:.2f}; {hi:.2f}]",
             R5=round(100 * r5.mean(), 2) if r5 is not None else "",
             SDM1=round(100 * np.exp(-np.sqrt(((c_xy1 - q_xy1) ** 2).sum(-1)) * 5e3).mean(), 2),
             SDM5=round(100 * sdm5.mean(), 2) if sdm5 is not None else "",
             AP=round(100 * np.nanmean(ap), 2) if ap is not None and np.isfinite(ap).any() else "",
             sai_so_TB_m=round(float(e.mean()), 1),
             trung_vi_sai_so_nhom_sai_m=round(float(np.median(sai)), 1) if len(sai) else "",
             P90_sai_so_nhom_sai_m=round(float(np.percentile(sai, 90)), 1) if len(sai) else "")
    if goc is not None:
        sua, hong, p = mcnemar(goc, hit)
        d.update(sua_dung_so_voi_moc=sua, lam_sai_so_voi_moc=hong, p_McNemar="%.2g" % p)
    if them:
        d.update(them)
    return d


def ghi(ten, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(OUT / ten, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("  đã lưu", OUT / ten)


def in_bang(rows, cot=("truong_hop", "so_truy_van", "R1", "R1_KTC95", "SDM1")):
    for r in rows:
        print("   " + " | ".join("%s=%s" % (c, r.get(c, "")) for c in cot))


def doc_descriptor(qkey, top10_lab):
    if not TOP5.is_file():
        print("  (không thấy %s, bỏ qua các dòng descriptor)" % TOP5)
        return None
    rows = {khoa(r["query"]): r for r in csv.DictReader(open(TOP5, encoding="utf-8-sig"))}
    n = len(qkey)
    pick_d = np.zeros(n, np.int64)
    pick_h = np.zeros(n, np.int64)

    def so(x):
        try:
            v = float(x)
            return v if math.isfinite(v) else math.inf
        except ValueError:
            return math.inf

    def mm(v, lon_tot):
        f = [x for x in v if math.isfinite(x)]
        if len(f) < 2 or max(f) == min(f):
            return [0.0] * len(v)
        lo, hi = min(f), max(f)
        return [0.0 if not math.isfinite(x) else ((x - lo) / (hi - lo) if lon_tot else (hi - x) / (hi - lo)) for x in v]

    for i, k in enumerate(qkey):
        r = rows[k]
        g = int(r["cot_vi_tri_dung"])
        d = [so(r["dW%d" % j]) for j in range(1, 6)]
        c = [float(r["cos%d" % j]) for j in range(1, 6)]
        if all(not math.isfinite(x) for x in d):
            pick_d[i] = 0
            pick_h[i] = 0
            continue
        m = min(d)
        cands = [j for j in range(5) if d[j] == m]
        dung = r["dung_descriptor"] in ("True", "1")
        pick_d[i] = g if (dung and g in cands) else next((j for j in cands if j != g), cands[0])
        a, b = mm(c, True), mm(d, False)
        s = [0.5 * a[j] + 0.5 * b[j] for j in range(5)]
        pick_h[i] = max(range(5), key=lambda j: (s[j], -j))
    return pick_d, pick_h


class Block(nn.Module):
    def __init__(self, d=384, h=6):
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
        q, k, v = qkv[0], qkv[1], qkv[2]
        a = (q @ k.transpose(-2, -1)) * (C // self.h) ** -0.5
        y = (a.softmax(-1) @ v).transpose(1, 2).reshape(B, N, C)
        x = x + self.proj(y)
        return x + self.fc2(self.act(self.fc1(self.norm2(x))))


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch = nn.Conv2d(3, 384, 16, 16)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 384))
        self.pos_embed = nn.Parameter(torch.zeros(1, 197, 384))
        self.blocks = nn.ModuleList([Block() for _ in range(12)])
        self.norm = nn.LayerNorm(384, eps=1e-6)
        self.fc = nn.Linear(384, 512)
        self.bn = nn.BatchNorm1d(512)

    def forward(self, x):
        x = self.patch(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls_token.expand(x.shape[0], -1, -1), x], 1) + self.pos_embed
        for b in self.blocks:
            x = b(x)
        return self.bn(self.fc(self.norm(x)[:, 0]))


def load_net():
    sd = torch.load(str(CKPT), map_location="cpu", weights_only=True)
    m = {}
    for k, v in sd.items():
        if k.startswith("backbone.backbone."):
            k2 = k[len("backbone.backbone."):]
            if k2.startswith("head."):
                continue
            k2 = (k2.replace("patch_embed.proj", "patch").replace("attn.qkv", "qkv").replace("attn.proj", "proj")
                  .replace("mlp.fc1", "fc1").replace("mlp.fc2", "fc2"))
            m[k2] = v
        elif k.startswith("head.head.classifier.add_block.0."):
            m["fc." + k.split(".")[-1]] = v
        elif k.startswith("head.head.classifier.add_block.1."):
            m["bn." + k.split(".")[-1]] = v
    net = Net()
    net.load_state_dict(m, strict=True)
    return net.to(DEV).eval()


def to_tensor(img: np.ndarray) -> np.ndarray:
    im = Image.fromarray(img).resize((SIZE, SIZE), Image.BICUBIC)
    a = (np.asarray(im, np.float32) / 255.0 - MEAN) / STD
    return a.transpose(2, 0, 1)


@torch.no_grad()
def embed(net, batch: np.ndarray) -> np.ndarray:
    x = torch.from_numpy(batch).to(DEV)
    f = net(x) + net(torch.flip(x, dims=[3]))
    return torch.nn.functional.normalize(f, dim=1).cpu().numpy()


def u8(a):
    return np.clip(a, 0, 255).astype(np.uint8)


def xoay(g):
    """Xoay ảnh quanh tâm góc g độ, nội suy bicubic, vùng ngoài khung bù đen (0)."""
    def f(img, rng):
        return np.asarray(Image.fromarray(img).rotate(g, resample=Image.BICUBIC, expand=False, fillcolor=(0, 0, 0)))
    return f


def sang(c):
    """Nhân tuyến tính độ sáng từng điểm ảnh: I'(y, x) = clip(c * I(y, x), 0, 255)."""
    return lambda img, rng: u8(img.astype(np.float32) * c)


def tuong_phan(c):
    """Co giãn độ tương phản quanh mức sáng trung bình mu: I'(y, x) = clip(mu + c * (I(y, x) - mu), 0, 255)."""
    def f(img, rng):
        a = img.astype(np.float32)
        m = a.mean()
        return u8(m + c * (a - m))
    return f


def mo_chuyen_dong(n):
    """Mờ chuyển động ngang: lấy trung bình đều 1 x n điểm ảnh liên tiếp (trọng số 1/n mỗi ô)."""
    def f(img, rng):
        import cv2
        ker = np.zeros((n, n), np.float32)
        ker[n // 2, :] = 1.0 / n
        return cv2.filter2D(img, -1, ker)
    return f


def che(p):
    """Che khuất ngẫu nhiên tỉ lệ diện tích p bằng khối xám (128) kích thước round(h*sqrt(p)) x round(w*sqrt(p))."""
    def f(img, rng):
        h, w = img.shape[:2]
        ch, cw = int(round(h * p ** 0.5)), int(round(w * p ** 0.5))
        y, x = int(rng.integers(0, h - ch + 1)), int(rng.integers(0, w - cw + 1))
        o = img.copy()
        o[y:y + ch, x:x + cw] = 128
        return o
    return f


NHOM = {
    "goc": [("goc", "ảnh gốc", lambda img, rng: img)],
    "Xoay": [("xoay_%+d" % g, "xoay %+d°" % g, xoay(g)) for g in (15, -15, 30, -30, 45, 90, 180)],
    "Độ sáng": [("sang_x%.1f" % c, "độ sáng ×%.1f" % c, sang(c)) for c in (0.5, 0.7, 1.3, 1.5)],
    "Tương phản": [("tuong_phan_x%.1f" % c, "tương phản ×%.1f" % c, tuong_phan(c)) for c in (0.5, 1.5)],
    "Mờ chuyển động": [("chuyen_dong_%d" % n, "mờ chuyển động %d px" % n, mo_chuyen_dong(n)) for n in (9, 21)],
    "Che khuất": [("che_%d" % int(p * 100), "che %d%%" % int(p * 100), che(p)) for p in (0.10, 0.25, 0.50)],
}


def tinh_dac_trung(net, files, ham, bs, ten):
    out = np.zeros((len(files), 512), np.float32)

    def chuan_bi(i):
        img = np.asarray(Image.open(files[i]).convert("RGB"))
        return to_tensor(ham(img, np.random.default_rng(SEED + i)))

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=4) as ex:
        for s in range(0, len(files), bs):
            idx = list(range(s, min(s + bs, len(files))))
            batch = np.stack(list(ex.map(chuan_bi, idx)))
            out[idx] = embed(net, batch)
            print("\r   %-24s %5d/%d  (%.0f s)" % (ten, idx[-1] + 1, len(files), time.time() - t0), end="", flush=True)
    print()
    return out


def ve_vi_du(file, OUTP):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Times New Roman"
    img = np.asarray(Image.open(file).convert("RGB"))
    items = [(n, lab, f) for g in NHOM.values() for (n, lab, f) in g]
    cols = 5
    rows = (len(items) + cols - 1) // cols
    fig, axs = plt.subplots(rows, cols, figsize=(3.0 * cols, 2.45 * rows))
    for ax in axs.ravel():
        ax.axis("off")
    for ax, (n, lab, f) in zip(axs.ravel(), items):
        ax.imshow(f(img, np.random.default_rng(SEED)))
        ax.set_title(lab, fontsize=10.5)
    fig.tight_layout()
    fig.savefig(OUTP, dpi=150)
    plt.close(fig)
    print("  đã lưu", OUTP)


def ve_duong(rows, base_r1, OUTP):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Times New Roman"
    nhom = [g for g in NHOM if g != "goc" and any(r["nhom"] == g for r in rows)]
    if not nhom:
        return
    cols = 3
    n_rows = (len(nhom) + cols - 1) // cols
    fig, axs = plt.subplots(n_rows, cols, figsize=(4.0 * cols, 3.6 * n_rows), squeeze=False)
    for ax in axs.ravel()[len(nhom):]:
        ax.axis("off")
    for ax, g in zip(axs.ravel(), nhom):
        rr = [r for r in rows if r["nhom"] == g]
        ys = [r.get("R1_hai_nhanh", r["R1"]) for r in rr]
        ax.plot(range(len(rr)), ys, "o-", color="#0B2E6E", linewidth=2.0, markersize=5.5)
        ax.axhline(base_r1, ls="--", c="#64748B", linewidth=1.2)
        for xi, yv in enumerate(ys):
            ax.text(xi, min(97, yv + 2.8), f"{yv:.1f}", ha="center", va="bottom", fontsize=8.5, color="#1E293B")
        ax.set_xticks(range(len(rr)))
        ax.set_xticklabels([r["muc"] for r in rr], rotation=28, ha="right", fontsize=9)
        ax.set_title(g, fontsize=11.5, fontweight="bold", color="#0B2E6E")
        ax.set_ylim(0, 102)
        ax.set_ylabel("R@1 (%)", fontsize=10)
        ax.grid(axis="y", ls=":", alpha=0.4)
    fig.tight_layout()
    fig.savefig(OUTP, dpi=220)
    plt.close(fig)
    print("  đã lưu", OUTP)
