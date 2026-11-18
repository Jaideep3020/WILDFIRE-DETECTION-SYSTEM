from __future__ import annotations

import csv
import json
import os
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from tqdm.auto import tqdm

from .common import digest, file_sha, read_json, write_json


def download_dataset(cfg):
    root = Path(cfg["data_root"])
    if (root / "Data" / "samples.csv").exists():
        print(f"Using dataset in place at {root} (no copy, no download)")
        return
    marker = root / ".local_copy_complete"
    if marker.exists():
        print(f"Dataset already present at {root}")
        return
    source = cfg.get("drive_data_root")
    if source and (Path(source) / "Data" / "samples.csv").exists():
        # Copy the Drive copy to fast local VM disk once per VM; resumable (skips same-size files).
        import shutil
        source = Path(source)
        files = [p for p in (source / "Data").rglob("*") if p.is_file()]
        for extra in ("README.md", "download_provenance.json"):
            if (source / extra).is_file():
                files.append(source / extra)
        for path in tqdm(files, desc="Copy HotSight from Drive to local disk"):
            target = root / path.relative_to(source)
            if target.exists() and target.stat().st_size == path.stat().st_size:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
        marker.write_text("copied from " + str(source), encoding="utf-8")
        print(f"Copied {len(files)} files from {source} to {root}")
        return
    from huggingface_hub import HfApi, snapshot_download
    previous = root / "download_provenance.json"
    requested = read_json(previous)["revision"] if previous.exists() and cfg["dataset_revision"] == "main" else cfg["dataset_revision"]
    revision = HfApi().dataset_info("hotsightdataset/HotSight", revision=requested).sha
    snapshot_download(repo_id="hotsightdataset/HotSight", repo_type="dataset", revision=revision,
                      local_dir=str(root), allow_patterns=["Data/**", "README.md"], max_workers=4)
    write_json(root / "download_provenance.json", {"repo_id": "hotsightdataset/HotSight", "revision": revision})
    print(f"Downloaded original hand-labelled data to {root}; revision={revision}")


def read_mask(path, height, width):
    # Masks are ASCII labels 1..5, NOT binary image bytes or overlay colours.
    raw = Path(path).read_bytes().strip()
    labels = np.frombuffer(raw, dtype=np.uint8)
    if labels.size != height * width or not np.all((labels >= 49) & (labels <= 53)):
        raise ValueError(f"Invalid HotSight mask: {path}; expected {height * width} ASCII digits 1..5")
    return (labels - 49).reshape(height, width).copy()


def read_rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB")).copy()


def frame_number(name):
    return int(Path(name).stem.removeprefix("f"))


def supplied_homography(path, frame):
    record = read_json(path)
    number = frame_number(frame)
    matches = [s for s in record["subsets"]
               if frame_number(s["frame_start"]) <= number <= frame_number(s["frame_end"])]
    if len(matches) != 1:
        raise ValueError(f"Expected one homography range for {frame} in {path}, got {len(matches)}")
    matrix = np.asarray(matches[0]["matrix"], dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError(f"Invalid homography in {path}")
    return matrix


def build_manifest(cfg):
    root = Path(cfg["data_root"]) / "Data"
    samples_path = root / "samples.csv"
    split_path = root / f"splits_{cfg['split']}.csv"
    if not samples_path.exists() or not split_path.exists():
        raise FileNotFoundError("Original Data/samples.csv or split CSV missing; run download first")
    with split_path.open(encoding="utf-8-sig", newline="") as f:
        split_rows = list(csv.DictReader(f))
    splits = {r["frame"].replace("\\", "/"): r["split"] for r in split_rows}
    if len(splits) != len(split_rows):
        raise ValueError("Duplicate frame keys in official split file")
    records, seen = [], set()
    with samples_path.open(encoding="utf-8-sig", newline="") as f:
        source_rows = list(csv.DictReader(f))
    for r in tqdm(source_rows, desc="Audit original data"):
        rgb_rel = Path(r["rgb_path"].replace("\\", "/"))
        clip_rel = rgb_rel.parent.parent
        frame = rgb_rel.stem
        key = (clip_rel / (frame + ".png")).as_posix()
        if key in seen or key not in splits:
            raise ValueError(f"Duplicate or unassigned sample: {key}")
        seen.add(key)
        split = {"validation": "val", "val": "val", "train": "train", "test": "test"}.get(splits[key])
        if split is None:
            raise ValueError(f"Invalid split for {key}")
        rgb_path = root / rgb_rel
        ir_path = root / r["ir_path"].replace("\\", "/")
        recovered = ir_path.with_name(frame + "_recovered.png")
        used_recovered = recovered.exists()
        if used_recovered:
            ir_path = recovered
        mask_path = root / clip_rel / "mask" / (frame + ".txt")
        homography_path = root / clip_rel / "homography" / "homography.json"
        for p in (rgb_path, ir_path, mask_path, homography_path):
            if not p.is_file():
                raise FileNotFoundError(p)
        with Image.open(rgb_path) as im:
            width, height = im.size
        with Image.open(ir_path) as im:
            ir_width, ir_height = im.size
            ir_mode = im.mode
        mask = read_mask(mask_path, height, width)
        supplied_homography(homography_path, frame)
        records.append({"id": key.removesuffix(".png").replace("/", "__"), "frame": frame,
                        "unit": r["unit"], "clip": clip_rel.name, "split": split,
                        "rgb": str(rgb_path.resolve()), "ir": str(ir_path.resolve()),
                        "mask": str(mask_path.resolve()), "homography": str(homography_path.resolve()),
                        "width": width, "height": height, "ir_width": ir_width, "ir_height": ir_height,
                        "ir_mode": ir_mode, "recovered_ir": used_recovered,
                        "sync_gap_s": float(r["nearest_gap_s"]),
                        "class_counts": np.bincount(mask.ravel(), minlength=5).tolist(),
                        "source_hashes": {"rgb": file_sha(rgb_path), "ir": file_sha(ir_path),
                                          "mask": file_sha(mask_path), "homography": file_sha(homography_path)}})
    if seen != set(splits):
        raise ValueError("Split CSV and samples.csv do not describe the same frames")
    counts = Counter(r["split"] for r in records)
    expected = {"graminoid": {"train": 427, "val": 69, "test": 455},
                "canopy": {"train": 406, "val": 49, "test": 496}}[cfg["split"]]
    if dict(counts) != expected:
        raise ValueError(f"Official split counts changed: {dict(counts)} != {expected}; inspect dataset revision")
    heldout = cfg["split"].capitalize()
    if any((r["unit"] == heldout) != (r["split"] == "test") for r in records):
        raise ValueError("Burn-held-out split leakage detected")
    cache = Path(cfg["cache_root"])
    audit = {"counts": dict(counts), "frames": len(records),
             "recovered_ir": sum(r["recovered_ir"] for r in records),
             "image_sizes": dict(Counter(f"{r['width']}x{r['height']}" for r in records)),
             "class_counts": np.sum([r["class_counts"] for r in records], axis=0).tolist()}
    portable = to_portable(records, cfg["data_root"])
    write_json(cache / f"manifest_{cfg['split']}.json", portable)
    write_json(cache / f"audit_{cfg['split']}.json", audit)
    # Persist the audit with the results too, so a reset or another machine does not re-audit 12 GB.
    saved = Path(cfg["output_root"]) / "manifests"
    write_json(saved / f"manifest_{cfg['split']}.json", portable)
    write_json(saved / f"audit_{cfg['split']}.json", audit)
    return records


PATH_FIELDS = ("rgb", "ir", "mask", "homography")


def to_portable(records, data_root):
    """Store file paths relative to data_root, so a saved audit works on any machine or mount point."""
    base = Path(data_root).resolve()
    return [{**r, **{k: Path(os.path.relpath(r[k], base)).as_posix() for k in PATH_FIELDS}} for r in records]


def resolve_paths(records, data_root):
    """Inverse of to_portable (absolute paths from older manifests are left unchanged)."""
    base = Path(data_root).resolve()
    return [{**r, **{k: (r[k] if os.path.isabs(r[k]) else str(base / r[k])) for k in PATH_FIELDS}} for r in records]


def load_manifest(cfg):
    return resolve_paths(read_json(Path(cfg["cache_root"]) / f"manifest_{cfg['split']}.json"), cfg["data_root"])


def resize_shape(height, width, longest):
    scale = min(1.0, longest / max(height, width)) if longest else 1.0
    return max(1, round(height * scale)), max(1, round(width * scale))


def load_cached(record):
    with np.load(record["cache"], allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def image_tensor(image):
    image = (image.astype(np.float32) / 255 - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))


def corrupt_rgb(image, kind, severity):
    """Synthetic stressors, not physical fog simulation or evidence of real-fog robustness."""
    if kind in ("none", "thermal_off"):
        return image.copy()
    if kind == "smoke":
        # Spatially varying plume (scattering-style blend). Deliberately a different generator
        # from the uniform "fog" veil used for training augmentation.
        h, w = image.shape[:2]
        rng = np.random.default_rng(int(image[::97, ::89].astype(np.int64).sum()) % (2**32))
        density = np.zeros((h, w), np.float32)
        for cells, weight in ((3, 1.0), (6, 0.5), (12, 0.25), (24, 0.125)):
            noise = rng.random((cells, cells * 2)).astype(np.float32)
            density += weight * cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
        density = (density - density.min()) / max(1e-6, float(density.max() - density.min()))
        opacity = np.clip(severity * 1.6 * density, 0, 0.97)[..., None]
        airlight = np.array([205, 205, 210], np.float32)
        return np.uint8(np.clip(image * (1 - opacity) + airlight * opacity, 0, 255))
    if kind == "fog":
        return np.uint8(np.clip((1 - severity) * image + severity * 220, 0, 255))
    if kind == "dark":
        return np.uint8(np.clip(image * (1 - severity), 0, 255))
    if kind == "blur":
        return cv2.GaussianBlur(image, (0, 0), max(0.1, severity * 5))
    raise ValueError(kind)


def thermal_representation(ir, mode):
    """Optional thermal pre-processing ablation. Input/output: HxWx3 uint8 (already warped).

    gray_clahe = [grayscale, CLAHE(grayscale), gradient magnitude]. Grayscale of a colour
    palette is an image-processing feature, not a temperature; treat it as an ablation only.
    """
    if mode == "color":
        return ir
    gray = cv2.cvtColor(np.ascontiguousarray(ir), cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.uint8(np.clip(np.sqrt(gx * gx + gy * gy), 0, 255))
    return np.stack([gray, clahe, grad], axis=2)


class TrainingDataset(Dataset):
    def __init__(self, records, cfg):
        self.records = [r for r in records if r["split"] == "train"]
        self.cfg = cfg
        if not self.records:
            raise ValueError("No training samples")

    def __len__(self):
        return len(self.records) * self.cfg["data"]["patches_per_image"]

    def __getitem__(self, index):
        record = self.records[index % len(self.records)]
        d = load_cached(record)
        rgb, ir, valid, target = d["rgb"], d["ir"], d["valid"], d["label"]
        size = self.cfg["data"]["crop_size"]
        ph, pw = max(0, size - target.shape[0]), max(0, size - target.shape[1])
        if ph or pw:
            rgb = np.pad(rgb, ((0, ph), (0, pw), (0, 0)), mode="edge")
            ir = np.pad(ir, ((0, ph), (0, pw), (0, 0)), mode="constant")
            valid = np.pad(valid, ((0, ph), (0, pw)), constant_values=0)
            target = np.pad(target, ((0, ph), (0, pw)), constant_values=255)
        h, w = target.shape
        y, x = random.randint(0, h - size), random.randint(0, w - size)
        if random.random() < self.cfg["data"]["fire_crop_probability"]:
            ys, xs = np.where(target < 2)
            if len(ys):
                pos = random.randrange(len(ys))
                y = int(np.clip(ys[pos] - random.randrange(size), 0, h - size))
                x = int(np.clip(xs[pos] - random.randrange(size), 0, w - size))
        arrays = [a[y:y+size, x:x+size].copy() for a in (rgb, ir, valid, target)]
        if self.cfg["data"].get("flip", True):
            if random.random() < 0.5:
                arrays = [np.flip(a, 1).copy() for a in arrays]
            if random.random() < 0.5:
                arrays = [np.flip(a, 0).copy() for a in arrays]
        rgb, ir, valid, target = arrays
        train_cfg = self.cfg["training"]
        if random.random() < train_cfg["rgb_corruption_probability"]:
            rgb = corrupt_rgb(rgb, random.choice(["fog", "dark", "blur"]), random.uniform(0.1, 0.5))
        if random.random() < train_cfg["thermal_dropout"]:
            valid[:] = 0
        ir = thermal_representation(ir, self.cfg["data"].get("thermal_repr", "color"))
        return {"rgb": image_tensor(rgb), "ir": image_tensor(ir),
                "valid": torch.from_numpy(valid[None].astype(np.float32)),
                "reliability": torch.tensor(float(d["reliability"]), dtype=torch.float32),
                "target": torch.from_numpy(target.astype(np.int64))}
