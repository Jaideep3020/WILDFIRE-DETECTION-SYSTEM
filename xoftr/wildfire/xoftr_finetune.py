"""Fine-tune the pretrained XoFTR matcher on HotSight with homography supervision.

The official XoFTR training needs depth maps and camera poses. HotSight has neither, so the
ground-truth correspondences come from the dataset's IR->RGB homography combined with a random
known warp of the thermal image. The supplied homographies are approximate (a few pixels), so
this adapts XoFTR to the domain; it cannot make it more accurate than that reference.

Only training-split pairs are used. The checkpoint is selected on validation-split pairs by the
real task: match, fit a homography, compare with the supplied one. The pretrained model is
evaluated first as "epoch 0", so best.ckpt is never worse than pretrained on validation.
"""
from __future__ import annotations

import csv
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from .common import PROJECT, atomic_torch_save, read_json, retry_io, seed_all, select_device, write_json
from .dataset import corrupt_rgb, read_rgb, supplied_homography

DEFAULTS = {"epochs": 8, "batch_size": 4, "learning_rate": 2e-5, "weight_decay": 0.1,
            "freeze_backbone_epochs": 2, "height": 360, "width": 640, "warp_jitter": 0.08,
            "failure_penalty_px": 50.0, "amp": False, "gradient_clip": 1.0}
COARSE, FINE, WINDOW = 8, 2, 5


def options(cfg):
    merged = dict(DEFAULTS)
    merged.update(cfg.get("xoftr_finetune", {}))
    if merged["height"] % 8 or merged["width"] % 8:
        raise ValueError("xoftr_finetune height and width must be divisible by 8")
    return merged


def finetune_dir(cfg):
    return Path(cfg["output_root"]) / f"xoftr_finetune_{cfg['split']}"


def finetuned_checkpoint(cfg):
    return finetune_dir(cfg) / "best.ckpt"


def build_training_model(checkpoint):
    sys.path.insert(0, str(PROJECT / "vendor" / "xoftr"))
    from src.xoftr import XoFTR
    from src.config.default import get_cfg_defaults
    def lower(value):
        return {k.lower(): lower(v) for k, v in value.items()} if hasattr(value, "items") else value
    config = lower(get_cfg_defaults())["xoftr"]
    # get_cfg_defaults(inference=True) mutates a shared default; force training mode explicitly.
    config["coarse"]["inference"] = config["match_coarse"]["inference"] = config["fine"]["inference"] = False
    model = XoFTR(config)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state["state_dict"], strict=True)
    return model


# ----------------------------------------------------------------------------- data
class PairDataset(Dataset):
    def __init__(self, records, opts):
        self.records, self.opts, self.cache = records, opts, {}

    def __len__(self):
        return len(self.records)

    def load(self, index):
        if index not in self.cache:
            r, (h, w) = self.records[index], (self.opts["height"], self.opts["width"])
            rgb, ir = read_rgb(r["rgb"]), read_rgb(r["ir"])
            H = supplied_homography(r["homography"], r["frame"])
            s_rgb = np.diag([w / rgb.shape[1], h / rgb.shape[0], 1.0])
            s_ir = np.diag([w / ir.shape[1], h / ir.shape[0], 1.0])
            self.cache[index] = (cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA),
                                 cv2.resize(ir, (w, h), interpolation=cv2.INTER_AREA),
                                 s_rgb @ H @ np.linalg.inv(s_ir))  # resized IR -> resized RGB
        return self.cache[index]

    def __getitem__(self, index):
        rgb, ir, ir_to_rgb = self.load(index)
        h, w = self.opts["height"], self.opts["width"]
        # Random known warp of the thermal image.
        j = self.opts["warp_jitter"]
        corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        moved = corners + np.float32([[random.uniform(-j, j) * w, random.uniform(-j, j) * h] for _ in range(4)])
        A = cv2.getPerspectiveTransform(corners, moved).astype(np.float64)
        ir = cv2.warpPerspective(ir, A, (w, h), flags=cv2.INTER_LINEAR)
        ir_to_rgb = ir_to_rgb @ np.linalg.inv(A)
        # Domain photometric augmentation.
        if random.random() < 0.4:
            rgb = corrupt_rgb(rgb, random.choice(["fog", "smoke", "dark", "blur"]), random.uniform(0.1, 0.5))
        gray0 = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gray1 = cv2.cvtColor(ir, cv2.COLOR_RGB2GRAY).astype(np.float32)
        if random.random() < 0.5:
            gray1 = np.clip(gray1 * random.uniform(0.7, 1.3) + random.uniform(-20, 20)
                            + np.random.normal(0, random.uniform(0, 6), gray1.shape), 0, 255).astype(np.float32)
        return {"image0": torch.from_numpy(gray0)[None] / 255, "image1": torch.from_numpy(gray1)[None] / 255,
                "H_1to0": torch.from_numpy(ir_to_rgb).float(),
                "H_0to1": torch.from_numpy(np.linalg.inv(ir_to_rgb)).float()}


# ----------------------------------------------------------------------------- supervision
def warp(points, H):
    """points [B, K, 2]; H [B, 1, 3, 3]. Points behind the plane are sent far outside the image."""
    homogeneous = torch.cat([points, torch.ones_like(points[..., :1])], -1) @ H[:, 0].transpose(-1, -2)
    z = homogeneous[..., 2:]
    result = homogeneous[..., :2] / z.clamp_min(1e-6)
    return torch.where(z > 1e-6, result, torch.full_like(result, -1e6))


def grid(h, w, device):
    ys, xs = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    return torch.stack([xs, ys], -1).float()  # [h, w, 2] as (x, y)


def outside(pt, w, h):
    return (pt[..., 0] < 0) | (pt[..., 0] >= w) | (pt[..., 1] < 0) | (pt[..., 1] >= h)


@torch.no_grad()
def coarse_supervision(data):
    device = data["image0"].device
    N, _, H0, W0 = data["image0"].shape
    h, w = H0 // COARSE, W0 // COARSE
    pts = (grid(h, w, device).reshape(1, h * w, 2) * COARSE).repeat(N, 1, 1)
    w0 = (warp(pts, data["H_0to1"][:, None]) / COARSE).round().long()   # image0 grid -> image1 coarse cell
    w1 = (warp(pts, data["H_1to0"][:, None]) / COARSE).round().long()
    index1 = w0[..., 0] + w0[..., 1] * w
    index0 = w1[..., 0] + w1[..., 1] * w
    index1[outside(w0, w, h)] = 0
    index0[outside(w1, w, h)] = 0
    arange = torch.arange(h * w, device=device)[None].repeat(N, 1)
    a0, a1 = arange.clone(), arange.clone()
    a0[index1 == 0] = 0
    a1[index0 == 0] = 0
    batch = torch.arange(N, device=device)[:, None]
    conf = torch.zeros(N, h * w, h * w, device=device)
    conf[batch, a0, index1] = 1
    conf[batch, index0, a1] = 1
    conf[:, 0, 0] = 0
    b, i, j = conf.nonzero(as_tuple=True)
    if len(b) == 0:
        b = i = j = torch.zeros(1, dtype=torch.long, device=device)
    data.update(conf_matrix_gt=conf, spv_b_ids=b, spv_i_ids=i, spv_j_ids=j)


@torch.no_grad()
def fine_supervision(data):
    device = data["image0"].device
    N, _, H0, W0 = data["image0"].shape
    h, w = H0 // FINE, W0 // FINE
    b_ids, i_ids, j_ids = data["b_ids"], data["i_ids"], data["j_ids"]
    WW = WINDOW * WINDOW
    if len(b_ids) == 0:
        data["conf_matrix_f_gt"] = torch.zeros(1, WW, WW, device=device)
        return
    stride = data["hw0_f"][0] // data["hw0_c"][0]
    base = (grid(h, w, device) * FINE).permute(2, 0, 1)[None]                 # [1, 2, h, w]
    unfolded = F.unfold(base, kernel_size=(WINDOW, WINDOW), stride=stride, padding=WINDOW // 2)
    unfolded = unfolded.reshape(2, WW, -1).permute(2, 1, 0)                    # [L, WW, 2]
    pt0, pt1 = unfolded[i_ids], unfolded[j_ids]                                # [M, WW, 2]
    w0 = warp(pt0, data["H_0to1"][b_ids][:, None]) / FINE
    w1 = warp(pt1, data["H_1to0"][b_ids][:, None]) / FINE
    wc = data["hw0_c"][1]
    ratio = COARSE // FINE
    origin0 = torch.stack([i_ids % wc, torch.div(i_ids, wc, rounding_mode="trunc")], 1) * ratio - WINDOW // 2
    origin1 = torch.stack([j_ids % wc, torch.div(j_ids, wc, rounding_mode="trunc")], 1) * ratio - WINDOW // 2
    w0 = (w0 - origin1[:, None]).round().long()
    w1 = (w1 - origin0[:, None]).round().long()
    index1 = w0[..., 0] + w0[..., 1] * WINDOW
    index0 = w1[..., 0] + w1[..., 1] * WINDOW
    index1[outside(w0, WINDOW, WINDOW)] = 0
    index0[outside(w1, WINDOW, WINDOW)] = 0
    loop_back = torch.gather(index0, 1, index1)
    correct = loop_back == torch.arange(WW, device=device)[None]
    correct[:, 0] = False
    conf = torch.zeros(len(b_ids), WW, WW, device=device)
    m, i = torch.where(correct)
    conf[m, i, index1[m, i]] = 1
    data["conf_matrix_f_gt"] = conf


def focal(prob, alpha=0.25, gamma=2.0):
    prob = prob.clamp(1e-6, 1 - 1e-6)
    return -alpha * (1 - prob).pow(gamma) * prob.log()


def matching_loss(data):
    gt = data["conf_matrix_gt"] == 1
    if gt.any():
        coarse = (focal(data["conf_matrix_0_to_1"][gt]) + focal(data["conf_matrix_1_to_0"][gt])).mean()
    else:
        coarse = data["conf_matrix_0_to_1"].sum() * 0
    fine_conf, fine_gt = data["conf_matrix_fine"], data["conf_matrix_f_gt"]
    if fine_conf.shape != fine_gt.shape:
        fine = fine_conf.sum() * 0
    else:
        pos, neg = fine_gt > 0, fine_gt == 0
        fine = (focal(fine_conf[pos]).mean() if pos.any() else fine_conf.sum() * 0) + \
               (focal(1 - fine_conf[neg]).mean() if neg.any() else fine_conf.sum() * 0)
    # Sub-pixel refinement: symmetric reprojection error (pixels) for matches that are already close.
    p0, p1, b = data["mkpts0_f_train"], data["mkpts1_f_train"], data["m_bids"]
    sub = p0.sum() * 0
    if len(b):
        d = ((warp(p0[:, None], data["H_0to1"][b][:, None])[:, 0] - p1).pow(2).sum(-1)
             + (warp(p1[:, None], data["H_1to0"][b][:, None])[:, 0] - p0).pow(2).sum(-1)) / 2
        close = d < 25.0
        if close.any():
            sub = d[close].mean()
    return 0.5 * coarse + 0.3 * fine + 0.04 * sub, {"coarse": float(coarse), "fine": float(fine), "sub": float(sub)}


# ----------------------------------------------------------------------------- validation
def validate(matcher, records, cfg, penalty):
    from .registration import compare_transforms, estimate_homography
    errors, accepted = [], 0
    for r in tqdm(records, desc="XoFTR validation", leave=False):
        rgb, ir = read_rgb(r["rgb"]), read_rgb(r["ir"])
        a, b, _ = matcher(rgb, ir)
        H, report = estimate_homography(a, b, rgb.shape, ir.shape, cfg["registration"])
        error = penalty
        if H is not None and report["accepted"]:
            accepted += 1
            value = compare_transforms(H, supplied_homography(r["homography"], r["frame"]), ir.shape)
            error = min(penalty, value) if np.isfinite(value) else penalty
        errors.append(error)
    return {"val_disagreement_px": float(np.mean(errors)), "val_median_px": float(np.median(errors)),
            "val_accept_rate": accepted / max(1, len(records))}


# ----------------------------------------------------------------------------- training
def finetune(cfg, records):
    """Returns the path of the selected checkpoint (best.ckpt). Resumable per epoch."""
    from .registration import XoFTRMatcher
    opts, out = options(cfg), finetune_dir(cfg)
    best_path, last_path = out / "best.ckpt", out / "last.ckpt"
    if (out / "done.json").exists() and best_path.exists():
        print(f"[skip] XoFTR fine-tuning already finished: {best_path}")
        return best_path
    pretrained = PROJECT / "weights" / "weights_xoftr_640.ckpt"
    if not pretrained.is_file():
        raise FileNotFoundError(f"Pretrained XoFTR checkpoint missing: {pretrained}")
    seed_all(cfg["seed"])
    device = select_device(cfg)
    torch.set_grad_enabled(True)
    gap = cfg["registration"]["max_sync_gap_s"]
    train_records = [r for r in records if r["split"] == "train" and r["sync_gap_s"] <= gap]
    val_records = [r for r in records if r["split"] == "val" and r["sync_gap_s"] <= gap]
    if not train_records or not val_records:
        raise ValueError("XoFTR fine-tuning needs train and validation pairs")
    model = build_training_model(pretrained).to(device)
    matcher_cfg = {**cfg, "registration": {**cfg["registration"], "checkpoint": str(pretrained)}}
    matcher = XoFTRMatcher(matcher_cfg)   # inference-mode copy used for validation
    optimizer = torch.optim.AdamW(model.parameters(), lr=opts["learning_rate"], weight_decay=opts["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and opts["amp"])
    history, start, best = [], 0, None
    if last_path.exists():
        state = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        history, start, best = state["history"], state["epoch"] + 1, state["best"]
    else:
        baseline = validate(matcher, val_records, cfg, opts["failure_penalty_px"])
        best = baseline["val_disagreement_px"]
        history.append({"epoch": 0, "train_loss": None, "coarse": None, "fine": None, "sub": None, **baseline,
                        "selected": True})
        atomic_torch_save({"state_dict": model.state_dict(), "epoch": 0, "source": "pretrained"}, best_path)
        print(f"pretrained XoFTR: {baseline}")
    loader = DataLoader(PairDataset(train_records, opts), batch_size=opts["batch_size"], shuffle=True,
                        num_workers=0, drop_last=True)
    for epoch in range(start, opts["epochs"]):
        model.train()
        for module in model.modules():   # keep pretrained normalisation statistics (small dataset)
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                module.eval()
        frozen = epoch < opts["freeze_backbone_epochs"]
        for p in model.backbone.parameters():
            p.requires_grad_(not frozen)
        total, parts, steps = 0.0, {"coarse": 0.0, "fine": 0.0, "sub": 0.0}, 0
        for batch in tqdm(loader, desc=f"XoFTR fine-tune {epoch + 1}/{opts['epochs']}"):
            data = {k: v.to(device) for k, v in batch.items()}
            coarse_supervision(data)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=scaler.is_enabled()):
                model(data)
                fine_supervision(data)
                loss, detail = matching_loss(data)
            if not torch.isfinite(loss):
                print("[warn] non-finite XoFTR loss; batch skipped")
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), opts["gradient_clip"])
            scaler.step(optimizer)
            scaler.update()
            total += float(loss.detach())
            steps += 1
            for k in parts:
                parts[k] += detail[k]
        matcher.model.load_state_dict({k: v.detach().clone() for k, v in model.state_dict().items()})
        matcher.model.eval()
        val = validate(matcher, val_records, cfg, opts["failure_penalty_px"])
        improved = val["val_disagreement_px"] < best
        if improved:
            best = val["val_disagreement_px"]
            atomic_torch_save({"state_dict": model.state_dict(), "epoch": epoch + 1, "source": "finetuned"}, best_path)
        steps = max(1, steps)
        history.append({"epoch": epoch + 1, "train_loss": total / steps, **{k: v / steps for k, v in parts.items()},
                        **val, "selected": improved})
        atomic_torch_save({"state_dict": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
                           "history": history, "best": best}, last_path)
        write_history(out / "history.csv", history)
        print(f"XoFTR epoch {epoch + 1}: loss={total / steps:.4f} {val} {'(new best)' if improved else ''}")
    write_history(out / "history.csv", history)
    selected = max((r["epoch"] for r in history if r["selected"]), default=0)
    write_json(out / "done.json", {"selected_epoch": selected, "best_val_disagreement_px": best,
               "note": "epoch 0 = pretrained weights; selected by validation agreement with the supplied homography"})
    del model, matcher
    return best_path


def write_history(path, history):
    def action():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
    retry_io(action)
