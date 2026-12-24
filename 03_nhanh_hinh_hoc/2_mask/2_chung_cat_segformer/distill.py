"""E1d v3: chưng cất ngược mask công trình (Mask2Former Swin-L -> SegFormer-B2 LoveDA).

Khác biệt so với distill.py (v2):
  teacher : Mask2Former Swin-L Buildings (ngưỡng 0,50 — quét ở sweep_teacher_v3.json, đạt IoU 0,797 trên vệ tinh)
            tô mask trực tiếp trên 6 ảnh VỆ TINH/vị trí (H80/H90/H100 × 2 năm) thuộc 1.017 vị trí có score >= 0,2.
  project : chiếu ngược mask vệ tinh năm mới (H80/H90/H100) sang 3 ảnh UAV bằng ma trận affine nghịch đảo
            từ labels.csv. Bỏ phiếu đa số: >= 2 phiếu -> 1 (công trình), 0 phiếu (phủ >= 2) -> 0 (nền),
            bất đồng (1 phiếu, thường là mép parallax) hoặc ngoài vùng phủ -> 255 (bỏ qua khi tính loss).
  student : fine-tune SegFormer-B2 khởi tạo từ wu-pr-gw/segformer-b2-finetuned-with-LoveDA
            (copy thẳng trọng số lớp Building=2 sang lớp 1, trung bình các lớp nền sang lớp 0),
            loss = CrossEntropy(ignore_index=255) + 0,5 * DiceLoss, học trên cả vệ tinh + UAV chiếu ngược.

Chỉ dùng vị trí train/validation trong labels.csv; tuyệt đối không dùng tập test.

  python distill_v3.py teacher --data_root D --labels labels.csv --out SAT_MASKS [--previews P]
  python distill_v3.py project --data_root D --labels labels.csv --satmasks SAT_MASKS --out UAV_LABELS [--previews P]
  python distill_v3.py student --data_root D --labels labels.csv --satmasks SAT_MASKS --uavlabels UAV_LABELS --out OUT
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).parent
DEV = "cuda:0" if torch.cuda.is_available() else "cpu"

TEACHER = dict(
    model="tomascanivari/mask2former-swin-large-coco-instance-finetuned-buildings",
    processor="facebook/mask2former-swin-large-coco-instance",
    threshold=0.50,
    mask_threshold=0.50,
    building_label_id=0,
)
STUDENT_BASE = dict(
    repo="wu-pr-gw/segformer-b2-finetuned-with-LoveDA",
    building_class_id=2,
    bg_class_ids=(1, 3, 4, 5, 6, 7),  # bỏ qua class 0 (Ignore) và class 2 (Building)
)
GEOM = dict(
    latitude=30.32,
    uav_m_per_px={"80": 0.0717, "90": 0.0831, "100": 0.0910},
    min_score=0.2,
)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
HEIGHTS = (80, 90, 100)


def flat(image_id: str) -> str:
    return image_id.replace("/", "__") + ".png"


def registrations(labels_csv: Path) -> dict[str, dict]:
    with open(labels_csv, newline="", encoding="utf-8") as f:
        return {r["location"]: r for r in csv.DictReader(f) if float(r["score"]) >= GEOM["min_score"]}


def sat_mpp(h: int) -> float:
    return (
        156543.03392
        * math.cos(math.radians(GEOM["latitude"]))
        / (2 ** 20)
        * {80: 640, 90: 768, 100: 896}[int(h)]
        / 512
    )


def affine_uav_to_sat(uav_shape, uav_mpp, sat_mpp_, angle_deg, shift=(0.0, 0.0), size=512):
    """Giống distill.py: pixel UAV (x, y) -> pixel vệ tinh (x, y)."""
    k = uav_mpp / sat_mpp_
    a = math.radians(angle_deg)
    A = k * np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]], dtype=np.float64)
    cu = np.array([(uav_shape[1] - 1) / 2.0, (uav_shape[0] - 1) / 2.0], dtype=np.float64)
    cs = np.array([(size - 1) / 2.0 + shift[0], (size - 1) / 2.0 + shift[1]], dtype=np.float64)
    return np.hstack([A, (cs - A @ cu)[:, None]])


def save_preview(img: Image.Image, mask_u8: np.ndarray, out_path: Path, is_tristate: bool = False):
    """Lưu ảnh xem nhanh: công trình tô đỏ; nếu tristate thì vùng 255 (bỏ qua) phủ xanh nhạt."""
    a = np.asarray(img.convert("RGB")).copy()
    if is_tristate:
        b = mask_u8 == 1
        ign = mask_u8 == 255
        a[b] = (a[b] * 0.45 + np.array([255, 40, 40]) * 0.55).astype(np.uint8)
        a[ign] = (a[ign] * 0.70 + np.array([40, 120, 255]) * 0.30).astype(np.uint8)
    else:
        b = mask_u8 > 127
        a[b] = (a[b] * 0.45 + np.array([255, 40, 40]) * 0.55).astype(np.uint8)
    im = Image.fromarray(a)
    im.thumbnail((640, 640))
    im.save(out_path, quality=85)


# ---------------- 1. teacher (Mask2Former trên ảnh VỆ TINH) ----------------
def build_sat_items(data_root: Path, reg: dict[str, dict], only_new_year: bool = False) -> list[str]:
    suffixes = ("",) if only_new_year else ("", "_old")
    items = []
    for loc in sorted(reg):
        for h in HEIGHTS:
            for v in suffixes:
                rel = f"train/satellite/{loc}/H{h}{v}.tif"
                if (data_root / rel).is_file():
                    items.append(rel)
    return items


class _SatDataset(torch.utils.data.Dataset):
    def __init__(self, data_root: Path, items: list[str]):
        self.data_root = data_root
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        rel = self.items[i]
        im = Image.open(self.data_root / rel).convert("RGB")
        return rel, im


def teacher(args):
    from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

    data_root = Path(args.data_root)
    reg = registrations(Path(args.labels))
    items = build_sat_items(data_root, reg, only_new_year=args.only_new_year)
    if args.limit:
        items = items[: args.limit]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [i for i in items if not (out_dir / flat(i)).is_file()]
    print(f"Teacher Mask2Former: tổng {len(items)} ảnh vệ tinh ({len(reg)} vị trí), còn phải tô {len(todo)}", flush=True)
    if not todo:
        return

    proc = AutoImageProcessor.from_pretrained(TEACHER["processor"])
    model = Mask2FormerForUniversalSegmentation.from_pretrained(TEACHER["model"]).to(DEV).eval()

    # Tự kiểm tra FP16 an toàn (tránh lỗi NaN trên một số dòng GPU như GTX 1650)
    use_fp16 = False
    if DEV.startswith("cuda") and not args.no_fp16:
        sample_im = Image.open(data_root / todo[0]).convert("RGB")
        with torch.inference_mode():
            inp = proc(images=[sample_im], return_tensors="pt").to(DEV)
            with torch.autocast("cuda", dtype=torch.float16):
                test_out = model(**inp)
            has_nan = (
                torch.isnan(test_out.class_queries_logits).any().item()
                or torch.isnan(test_out.masks_queries_logits).any().item()
            )
            use_fp16 = not has_nan
        del inp, test_out
        torch.cuda.empty_cache()
    print(f"Thiết bị: {DEV} | AMP FP16: {use_fp16} | batch_size: {args.batch_size} | threshold: {args.threshold}", flush=True)

    prev_dir = Path(args.previews) if args.previews else None
    if prev_dir:
        prev_dir.mkdir(parents=True, exist_ok=True)

    def collate(batch):
        return [b[0] for b in batch], [b[1] for b in batch]

    loader = torch.utils.data.DataLoader(
        _SatDataset(data_root, todo),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        collate_fn=collate,
    )

    t0 = time.time()
    done = 0
    saved_prev = 0
    for rels, imgs in loader:
        sizes = [im.size[::-1] for im in imgs]
        with torch.inference_mode():
            inp = proc(images=imgs, return_tensors="pt").to(DEV)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                out = model(**inp)
            # Ép về float32 trước post_process cho ổn định
            out.class_queries_logits = out.class_queries_logits.float()
            out.masks_queries_logits = out.masks_queries_logits.float()
            results = proc.post_process_instance_segmentation(
                out,
                threshold=args.threshold,
                mask_threshold=TEACHER["mask_threshold"],
                target_sizes=sizes,
            )
        for rel, im, sz, res in zip(rels, imgs, sizes, results):
            seg = res["segmentation"].cpu().numpy()
            keep_ids = [s["id"] for s in res["segments_info"] if s["label_id"] == TEACHER["building_label_id"]]
            mask = np.isin(seg, keep_ids) if keep_ids else np.zeros(sz, dtype=bool)
            mask_u8 = mask.astype(np.uint8) * 255
            Image.fromarray(mask_u8).save(out_dir / flat(rel))
            if prev_dir and saved_prev < args.n_previews:
                save_preview(im, mask_u8, prev_dir / (flat(rel)[:-4] + ".jpg"), is_tristate=False)
                saved_prev += 1
        done += len(rels)
        if done % 200 < args.batch_size or done == len(todo):
            el = time.time() - t0
            rem = (len(todo) - done) * el / max(done, 1) / 60.0
            print(f"  {done}/{len(todo)} ({el:.0f}s, còn ~{rem:.1f} phút)", flush=True)
    print(f"Teacher xong trong {(time.time() - t0) / 60.0:.1f} phút", flush=True)


# ---------------- 2. project (chiếu ngược VỆ TINH -> UAV) ----------------
def project(args):
    import cv2

    data_root = Path(args.data_root)
    sat_dir = Path(args.satmasks)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    prev_dir = Path(args.previews) if args.previews else None
    if prev_dir:
        prev_dir.mkdir(parents=True, exist_ok=True)

    reg = registrations(Path(args.labels))
    sat_suffixes = ("", "_old") if args.use_both_years else ("",)
    done = skipped = saved_prev = 0
    t0 = time.time()

    for loc, r in sorted(reg.items()):
        sat_files = []
        for hs in HEIGHTS:
            for v in sat_suffixes:
                p = sat_dir / flat(f"train/satellite/{loc}/H{hs}{v}.tif")
                if p.is_file():
                    sat_files.append((hs, p))
        min_needed = 3 if not args.use_both_years else 4
        if len(sat_files) < min_needed:
            skipped += 1
            continue

        sat_masks = []
        for hs, p in sat_files:
            m = (cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
            sat_masks.append((hs, m))

        shift_m = np.array(json.loads(r["shift_m"]), dtype=np.float64)
        angle = float(r["angle"])

        for hu in HEIGHTS:
            uav_rel = f"train/drone/{loc}/H{hu}.JPG"
            uav_path = data_root / uav_rel
            if not uav_path.is_file():
                continue
            with Image.open(uav_path) as im_u:
                W_u, H_u = im_u.size
            votes = np.zeros((H_u, W_u), dtype=np.int32)
            cover = np.zeros((H_u, W_u), dtype=np.int32)

            for hs, ms in sat_masks:
                M_u2s = affine_uav_to_sat(
                    (H_u, W_u),
                    GEOM["uav_m_per_px"][str(hu)],
                    sat_mpp(hs),
                    angle,
                    tuple(shift_m / sat_mpp(hs)),
                    size=ms.shape[1],
                )
                M_s2u = cv2.invertAffineTransform(M_u2s)
                votes += cv2.warpAffine(ms, M_s2u, (W_u, H_u), flags=cv2.INTER_NEAREST)
                cover += cv2.warpAffine(np.ones_like(ms), M_s2u, (W_u, H_u), flags=cv2.INTER_NEAREST)

            # Quy tắc bỏ phiếu đa số: chắc chắn công trình -> 1, chắc chắn nền -> 0, bất đồng/ngoài vùng -> 255
            label = np.full((H_u, W_u), 255, dtype=np.uint8)
            min_cov = 2
            min_yes = 2 if not args.use_both_years else (len(sat_masks) + 1) // 2
            label[(cover >= min_cov) & (votes == 0)] = 0
            label[(cover >= min_cov) & (votes >= min_yes)] = 1
            cv2.imwrite(str(out_dir / flat(uav_rel)), label)

            if prev_dir and saved_prev < args.n_previews and hu == 90:
                save_preview(Image.open(uav_path), label, prev_dir / (flat(uav_rel)[:-4] + ".jpg"), is_tristate=True)
                saved_prev += 1

        done += 1
        if done % 200 == 0:
            print(f"  đã chiếu ngược {done}/{len(reg)} vị trí ({time.time() - t0:.0f}s)", flush=True)

    print(f"Chiếu ngược xong: {done} vị trí thành công, bỏ qua {skipped} ({time.time() - t0:.1f}s)", flush=True)


# ---------------- 3. student (SegFormer-B2 khởi tạo từ LoveDA) ----------------
def build_student_model():
    from transformers import AutoModelForSemanticSegmentation, SegformerImageProcessor

    model = AutoModelForSemanticSegmentation.from_pretrained(STUDENT_BASE["repo"])
    old_clf = model.decode_head.classifier
    in_ch = old_clf.in_channels
    new_clf = torch.nn.Conv2d(in_ch, 2, kernel_size=1)
    with torch.no_grad():
        b_id = STUDENT_BASE["building_class_id"]
        bg_ids = list(STUDENT_BASE["bg_class_ids"])
        new_clf.weight[1].copy_(old_clf.weight[b_id])
        new_clf.bias[1].copy_(old_clf.bias[b_id])
        new_clf.weight[0].copy_(old_clf.weight[bg_ids].mean(dim=0))
        new_clf.bias[0].copy_(old_clf.bias[bg_ids].mean(dim=0))
    model.decode_head.classifier = new_clf
    model.config.num_labels = 2
    model.config.id2label = {0: "background", 1: "building"}
    model.config.label2id = {"background": 0, "building": 1}

    processor = SegformerImageProcessor(
        do_resize=True,
        size={"height": 512, "width": 512},
        do_rescale=True,
        do_normalize=True,
        image_mean=[0.485, 0.456, 0.406],
        image_std=[0.229, 0.224, 0.225],
    )
    return model, processor


def split_items(labels_csv: Path, satmasks: Path, uavlabels: Path):
    reg = registrations(labels_csv)
    items = {"train": [], "validation": []}
    for loc, r in sorted(reg.items()):
        sp = r["split"]
        if sp not in items:
            continue
        for h in HEIGHTS:
            u = f"train/drone/{loc}/H{h}.JPG"
            if (uavlabels / flat(u)).is_file():
                items[sp].append(u)
            for v in ("", "_old"):
                s = f"train/satellite/{loc}/H{h}{v}.tif"
                if (satmasks / flat(s)).is_file():
                    items[sp].append(s)
    return items["train"], items["validation"]


class Pairs(torch.utils.data.Dataset):
    def __init__(self, items, data_root: Path, satmasks: Path, uavlabels: Path, augment: bool):
        self.items = items
        self.data_root = data_root
        self.satmasks = satmasks
        self.uavlabels = uavlabels
        self.augment = augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        image_id = self.items[i]
        uav = "drone" in image_id
        x = Image.open(self.data_root / image_id).convert("RGB").resize((512, 512), Image.Resampling.BICUBIC)
        src = (self.uavlabels if uav else self.satmasks) / flat(image_id)
        y = np.asarray(Image.open(src).convert("L").resize((512, 512), Image.Resampling.NEAREST)).astype(np.int64)
        # satmasks (teacher): 0/255 -> 0/1; uavlabels (chiếu ngược): đã là 0/1/255
        if not uav:
            y = (y > 127).astype(np.int64)
        x = torch.from_numpy(np.asarray(x).copy()).permute(2, 0, 1).float() / 255.0
        y = torch.from_numpy(y)
        if self.augment:
            k = int(torch.randint(4, ()))
            x = torch.rot90(x, k, (1, 2))
            y = torch.rot90(y, k, (0, 1))
            if torch.rand(()) < 0.5:
                x = x.flip(2)
                y = y.flip(1)
            # Biến thiên sáng/tương phản nhẹ để thu hẹp khoảng cách miền UAV <-> vệ tinh
            x = (x * (0.8 + 0.4 * torch.rand(())) + 0.1 * (torch.rand(()) - 0.5)).clamp(0.0, 1.0)
        return (x - MEAN) / STD, y, int(uav)


def ce_dice_loss(logits: torch.Tensor, y: torch.Tensor, weight: torch.Tensor, dice_weight: float = 0.5) -> torch.Tensor:
    valid = y != 255
    if not valid.any():
        return logits.sum() * 0.0
    ce = F.cross_entropy(logits, y, weight=weight, ignore_index=255)
    if dice_weight <= 0:
        return ce
    p1 = logits.softmax(dim=1)[:, 1][valid]
    t1 = (y == 1).float()[valid]
    inter = (p1 * t1).sum()
    denom = p1.sum() + t1.sum()
    dice = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)
    return ce + dice_weight * dice


def evaluate(model, loader, use_amp: bool):
    model.eval()
    stat = {0: [0, 0, 0], 1: [0, 0, 0]}
    with torch.inference_mode():
        for x, y, dom in loader:
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(pixel_values=x.to(DEV)).logits
            pred = F.interpolate(logits.float(), size=y.shape[-2:], mode="bilinear", align_corners=False).argmax(1).cpu() == 1
            gt, known = y == 1, y != 255
            for d in (0, 1):
                s = dom == d
                stat[d][0] += int((pred[s] & gt[s] & known[s]).sum())
                stat[d][1] += int((pred[s] & ~gt[s] & known[s]).sum())
                stat[d][2] += int((~pred[s] & gt[s] & known[s]).sum())
    model.train()
    out = {}
    for d, name in ((0, "satellite"), (1, "uav")):
        tp, fp, fn = stat[d]
        out[name] = dict(
            iou=tp / max(tp + fp + fn, 1),
            precision=tp / max(tp + fp, 1),
            recall=tp / max(tp + fn, 1),
        )
    out["mean_iou"] = (out["satellite"]["iou"] + out["uav"]["iou"]) / 2.0
    return out


def student(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    model, processor = build_student_model()
    model = model.to(DEV)

    data_root = Path(args.data_root)
    satmasks = Path(args.satmasks)
    uavlabels = Path(args.uavlabels)
    train_items, val_items = split_items(Path(args.labels), satmasks, uavlabels)
    print(
        f"Student SegFormer-B2 (LoveDA init): train {len(train_items)} ảnh "
        f"({sum('drone' in i for i in train_items)} UAV, {sum('satellite' in i for i in train_items)} SAT) | "
        f"val {len(val_items)} ảnh ({sum('drone' in i for i in val_items)} UAV)",
        flush=True,
    )

    tl = torch.utils.data.DataLoader(
        Pairs(train_items, data_root, satmasks, uavlabels, augment=True),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        drop_last=True,
        pin_memory=DEV.startswith("cuda"),
        persistent_workers=args.workers > 0,
    )
    vl = torch.utils.data.DataLoader(
        Pairs(val_items, data_root, satmasks, uavlabels, augment=False),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=DEV.startswith("cuda"),
    )

    # Tự kiểm tra FP16 an toàn trên GPU hiện tại
    use_amp = False
    if DEV.startswith("cuda") and not args.no_fp16:
        with torch.inference_mode():
            x0 = torch.zeros(1, 3, 512, 512, device=DEV)
            with torch.autocast("cuda", dtype=torch.float16):
                l0 = model(pixel_values=x0).logits
            use_amp = not torch.isnan(l0).any().item()
        del x0, l0
        torch.cuda.empty_cache()
    print(f"Thiết bị: {DEV} | AMP FP16: {use_amp} | epochs: {args.epochs} | lr: {args.lr} | dice_w: {args.dice_weight}", flush=True)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    history = [dict(epoch=0, **evaluate(model, vl, use_amp))]
    print(history[-1], flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = args.epochs * len(tl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total_steps, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    weight = torch.tensor([1.0, args.building_weight], device=DEV)

    best = history[0]["mean_iou"]
    model.save_pretrained(out_dir / "segformer_distill")
    processor.save_pretrained(out_dir / "segformer_distill")

    t0 = time.time()
    step_count = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for step, (x, y, _) in enumerate(tl, 1):
            x = x.to(DEV, non_blocking=True)
            y = y.to(DEV, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(pixel_values=x).logits
            up = F.interpolate(logits.float(), size=y.shape[-2:], mode="bilinear", align_corners=False)
            loss = ce_dice_loss(up, y, weight=weight, dice_weight=args.dice_weight)

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            old_scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= old_scale and step_count < total_steps:
                sched.step()
                step_count += 1

            running += float(loss.detach())
            if step % 100 == 0 or step == len(tl):
                print(
                    f"epoch {epoch}/{args.epochs} step {step}/{len(tl)} "
                    f"loss {running / step:.4f} ({(time.time() - t0) / 60:.1f} phút)",
                    flush=True,
                )

        ev = dict(epoch=epoch, **evaluate(model, vl, use_amp))
        history.append(ev)
        print(ev, flush=True)
        if ev["mean_iou"] > best:
            best = ev["mean_iou"]
            model.save_pretrained(out_dir / "segformer_distill")
            processor.save_pretrained(out_dir / "segformer_distill")
            print(f"  -> Lưu best mới: mean_iou = {best:.4f}", flush=True)

    summary = dict(
        version="v3_reverse_distill",
        history=history,
        best_mean_iou=best,
        teacher=TEACHER,
        student_base=STUDENT_BASE,
        geometry=GEOM,
        args=vars(args),
        train_images=len(train_items),
        val_images=len(val_items),
        seconds=round(time.time() - t0, 1),
    )
    (out_dir / "student_result.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Xong huấn luyện! Best val mean_iou = {best:.4f} | lưu tại {out_dir / 'segformer_distill'}", flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("teacher")
    t.add_argument("--data_root", required=True)
    t.add_argument("--labels", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--previews", default=None)
    t.add_argument("--n_previews", type=int, default=24)
    t.add_argument("--threshold", type=float, default=TEACHER["threshold"])
    t.add_argument("--batch_size", type=int, default=4)
    t.add_argument("--workers", type=int, default=2)
    t.add_argument("--only_new_year", action="store_true")
    t.add_argument("--no_fp16", action="store_true")
    t.add_argument("--limit", type=int, default=0)

    j = sub.add_parser("project")
    j.add_argument("--data_root", required=True)
    j.add_argument("--labels", required=True)
    j.add_argument("--satmasks", required=True)
    j.add_argument("--out", required=True)
    j.add_argument("--previews", default=None)
    j.add_argument("--n_previews", type=int, default=24)
    j.add_argument("--use_both_years", action="store_true")

    s = sub.add_parser("student")
    s.add_argument("--data_root", required=True)
    s.add_argument("--labels", required=True)
    s.add_argument("--satmasks", required=True)
    s.add_argument("--uavlabels", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--epochs", type=int, default=10)
    s.add_argument("--batch_size", type=int, default=8)
    s.add_argument("--lr", type=float, default=6e-5)
    s.add_argument("--building_weight", type=float, default=1.0)
    s.add_argument("--dice_weight", type=float, default=0.5)
    s.add_argument("--workers", type=int, default=2)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--no_fp16", action="store_true")

    a = p.parse_args()
    {"teacher": teacher, "project": project, "student": student}[a.cmd](a)


if __name__ == "__main__":
    main()
