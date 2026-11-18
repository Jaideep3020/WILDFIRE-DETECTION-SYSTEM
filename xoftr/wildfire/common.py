from __future__ import annotations

import copy
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def retry_io(action, attempts=5, delay=3.0):
    """Google Drive's mounted filesystem occasionally fails transiently; retry before giving up."""
    import time
    for attempt in range(attempts):
        try:
            return action()
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(delay * (attempt + 1))


def write_json(path, value):
    path = Path(path)
    text = json.dumps(value, indent=2, allow_nan=False)
    def action():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    retry_io(action)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_config(path):
    cfg = read_json(path)
    if cfg["split"] not in {"graminoid", "canopy"}:
        raise ValueError("split must be graminoid or canopy")
    return normalize_config(cfg)


REGISTRATION_METHODS = ("xoftr", "xoftr_fallback", "xoftr_pooled", "provided", "rgb")
XOFTR_METHODS = ("xoftr", "xoftr_fallback", "xoftr_pooled")
MODEL_NAMES = ("rgb", "thermal", "early", "cmx", "cmx_gated")
BACKBONES = ("mit_b0", "mit_b2")
THERMAL_REPRS = ("color", "gray_clahe")
LOSSES = ("ce", "focal")
LADDER_DEFAULTS = {"screen_epochs": 15,          # epochs for every variant inside an ablation study
                   "min_recall_gain": 0.005,     # a change is kept only if Active recall rises by at least this
                   "max_precision_drop": 0.05,   # ... and Active precision falls by no more than this
                   "max_miou_drop": 0.02,        # ... and mIoU falls by no more than this
                   "recall_target": 0.90,        # A9: Active-fire recall the alarm threshold must reach on validation
                   "robust_val": [["smoke", 0.6], ["fog", 0.4]]}   # A7: corrupted validation sets


def normalize_config(cfg):
    """Validate a config dictionary and fill defaults. Safe to call repeatedly."""
    if cfg["split"] not in {"graminoid", "canopy"}:
        raise ValueError("split must be graminoid or canopy")
    if cfg["registration"]["method"] not in REGISTRATION_METHODS:
        raise ValueError(f"registration.method must be one of {REGISTRATION_METHODS}")
    if cfg["model"]["name"] not in MODEL_NAMES:
        raise ValueError(f"model.name must be one of {MODEL_NAMES}")
    if cfg["model"]["backbone"] not in BACKBONES:
        raise ValueError(f"model.backbone must be one of {BACKBONES}")
    cfg["registration"].setdefault("weights", "pretrained")
    if cfg["registration"]["weights"] not in ("pretrained", "finetuned"):
        raise ValueError("registration.weights must be pretrained or finetuned")
    cfg["registration"]["checkpoint"] = (str(Path(cfg["output_root"]) / f"xoftr_finetune_{cfg['split']}" / "best.ckpt")
                                         if cfg["registration"]["weights"] == "finetuned"
                                         else "weights/weights_xoftr_640.ckpt")
    cfg["data"].setdefault("thermal_repr", "color")
    cfg["data"].setdefault("flip", True)
    t = cfg["training"]
    t.setdefault("loss", "ce")                  # ce or focal; defaults keep the original recipe
    t.setdefault("class_weights", True)
    t.setdefault("focal_gamma", 2.0)
    t.setdefault("tversky_weight", 0.0)         # 0 = off; Tversky on Active+Smoldering, beta>alpha favours recall
    t.setdefault("tversky_alpha", 0.3)
    t.setdefault("tversky_beta", 0.7)
    if t["loss"] not in LOSSES:
        raise ValueError(f"training.loss must be one of {LOSSES}")
    cfg["evaluation"].setdefault("active_threshold", None)   # None = argmax; a number marks Active where p >= it
    ladder = cfg.setdefault("ladder", {})
    for key, value in LADDER_DEFAULTS.items():
        ladder.setdefault(key, copy.deepcopy(value))
    if cfg["data"]["thermal_repr"] not in THERMAL_REPRS:
        raise ValueError(f"data.thermal_repr must be one of {THERMAL_REPRS}")
    if cfg["model"].get("pretrained_file", "auto") in ("auto", "", None) or \
            Path(cfg["model"]["pretrained_file"]).name != f"{cfg['model']['backbone']}_imagenet.pth":
        cfg["model"]["pretrained_file"] = f"weights/{cfg['model']['backbone']}_imagenet.pth"
    crop, stride = cfg["data"]["crop_size"], cfg["data"]["stride"]
    if crop < 64 or crop % 32 or not 0 < stride <= crop:
        raise ValueError("crop_size must be >=64 and divisible by 32; 0<stride<=crop")
    for section, field in [("registration", "checkpoint"), ("model", "pretrained_file")]:
        p = Path(cfg[section][field])
        if not p.is_absolute():
            cfg[section][field] = str(PROJECT / p)
    return cfg


def select_device(cfg):
    requested = cfg.get("device", "cuda")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. In Colab select Runtime > Change runtime type > GPU, or set device=cpu for tests.")
    return torch.device(requested)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_dir(cfg):
    return Path(cfg["output_root"]) / cfg["run_name"]


def atomic_torch_save(obj, path):
    path = Path(path)
    def action():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        torch.save(obj, tmp)
        os.replace(tmp, path)
    retry_io(action)
