"""Persist numeric XoFTR correspondences and readable pair visualizations."""
import csv
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .common import read_json, run_dir, write_json
from .dataset import corrupt_rgb, read_rgb


def export_matches(cfg, record, signature, match_path, report_path,
                   corruption="none", severity=0.0, force=False):
    destination = Path(cfg["output_root"]) / "matching_pairs" / signature / record["id"]
    outputs = [destination / name for name in ("matches.npz", "matches.csv", "matches.jpg", "registration.json")]
    if not force and all(p.is_file() for p in outputs):
        return destination
    destination.mkdir(parents=True, exist_ok=True)
    report = read_json(report_path)
    with np.load(match_path, allow_pickle=False) as z:
        a, b, confidence = z["rgb"], z["ir"], z["confidence"]
    errors = np.full(len(a), np.nan)
    if report.get("matrix") is not None and len(b):
        projected = cv2.perspectiveTransform(b[None].astype(np.float32), np.asarray(report["matrix"]))[0]
        errors = np.linalg.norm(projected - a, axis=1)
    with (destination / "matches.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["rgb_x", "rgb_y", "thermal_x", "thermal_y", "match_confidence", "reprojection_error_rgb_px"])
        for p, q, score, error in zip(a, b, confidence, errors):
            writer.writerow([*map(float, p), *map(float, q), float(score), float(error) if np.isfinite(error) else ""])
    shutil.copyfile(match_path, destination / "matches.npz")
    report.update(sample_id=record["id"], split=record["split"],
                  coordinate_system="original unresized RGB and thermal pixel coordinates",
                  rgb_source=record["rgb"], thermal_source=record["ir"],
                  corruption=corruption, severity=severity,
                  visualization="highest-confidence subset only; NPZ and CSV contain all matches")
    write_json(destination / "registration.json", report)

    rgb = corrupt_rgb(read_rgb(record["rgb"]), corruption, severity)
    thermal = read_rgb(record["ir"])
    preview_width = 640
    def resize(image):
        scale = preview_width / image.shape[1]
        return cv2.resize(image, (preview_width, round(image.shape[0] * scale))), scale
    left, left_scale = resize(rgb)
    right, right_scale = resize(thermal)
    margin, gap = 64, 24
    canvas = np.full((max(left.shape[0], right.shape[0]) + margin, preview_width*2 + gap, 3), 24, np.uint8)
    canvas[margin:margin+left.shape[0], :preview_width] = left
    canvas[margin:margin+right.shape[0], preview_width+gap:] = right
    limit = int(cfg.get("exports", {}).get("max_visualized_matches", 150))
    order = np.argsort(confidence)[::-1][:max(0, limit)]
    for index in order:
        p = tuple(np.rint(a[index] * left_scale + [0, margin]).astype(int))
        q = tuple(np.rint(b[index] * right_scale + [preview_width+gap, margin]).astype(int))
        good = np.isfinite(errors[index]) and errors[index] <= cfg["registration"]["ransac_threshold_px"]
        colour = (70, 230, 120) if good else (255, 150, 40)
        cv2.line(canvas, p, q, colour, 1, cv2.LINE_AA)
        cv2.circle(canvas, p, 2, colour, -1)
        cv2.circle(canvas, q, 2, colour, -1)
    title = f"{record['id']} | matches={len(a)} | registration={'accepted' if report['accepted'] else 'rejected'}"
    cv2.putText(canvas, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(canvas, "RGB (left) / thermal (right); green: within fitted-H threshold; orange: other", (10, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46, (220, 220, 220), 1, cv2.LINE_AA)
    Image.fromarray(canvas).save(destination / "matches.jpg", quality=90)
    return destination
