from __future__ import annotations

import csv
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from tqdm.auto import tqdm

from . import CLASSES, COLORS
from .anomaly import anomaly_candidates
from .common import file_sha, read_json, run_dir, select_device, write_json
from .dataset import (SMOKE_KINDS, corrupt_rgb, corrupt_thermal, load_cached, read_mask, read_rgb,
                      smoke_opacity, supplied_homography)
from .inference import predict_tiled
from .metrics import BinaryPR, confusion_matrix, summarize
from .model import WildfireCMX


def components(mask, probabilities, minimum):
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    result = []
    for i in range(1, n):
        x, y, w, h, area = map(int, stats[i])
        if area >= minimum:
            result.append({"box_xywh": [x, y, w, h], "area_pixels": area,
                           "centroid_xy": centroids[i].tolist(),
                           "mean_probability": float(probabilities[labels == i].mean())})
    return result


def save_confusion(cm, output):
    fig, ax = plt.subplots(figsize=(7, 6))
    normalized = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    image = ax.imshow(normalized, vmin=0, vmax=1, cmap="Blues")
    for y in range(5):
        for x in range(5):
            ax.text(x, y, f"{normalized[y,x]:.2f}", ha="center", va="center",
                    color="white" if normalized[y,x] > 0.5 else "black")
    ax.set_xticks(range(5), CLASSES, rotation=35, ha="right")
    ax.set_yticks(range(5), CLASSES)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def evaluate(cfg, records, checkpoint=None, split=None, corruption="none", severity=0.0,
             output_suffix="", save_outputs=True, use_calibrated=True):
    device = select_device(cfg)
    split = split or cfg["evaluation"]["split"]
    selected = [r for r in records if r["split"] == split]
    if not selected:
        raise ValueError(f"No samples for split {split}")
    checkpoint = Path(checkpoint) if checkpoint else run_dir(cfg) / "best.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    trained_cfg = state["config"]
    if trained_cfg["split"] != cfg["split"] or trained_cfg["model"] != cfg["model"]:
        raise ValueError("Checkpoint model or held-out split differs from requested configuration")
    model = WildfireCMX(trained_cfg, initialize_pretrained=False).to(device)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    label = f"{split}{output_suffix}" if corruption == "none" else f"{split}_{corruption}_{severity:g}{output_suffix}"
    output = run_dir(cfg) / "evaluation" / label
    output.mkdir(parents=True, exist_ok=True)
    full_cm, footprint_cm = np.zeros((5, 5), np.int64), np.zeros((5, 5), np.int64)
    pr = {name: BinaryPR() for name in CLASSES[:2]}
    frame_cm = {name: np.zeros((2, 2), np.int64) for name in CLASSES[:2]}
    rows, failures, elapsed = [], 0, 0.0
    threshold_path = run_dir(cfg) / "alarm_thresholds.json"
    calibration = read_json(threshold_path) if threshold_path.exists() and use_calibrated else None
    if calibration is not None and calibration.get("checkpoint_sha256") != file_sha(checkpoint):
        raise ValueError("Alarm thresholds belong to a different checkpoint. Rerun calibrate.")
    thresholds = calibration["thresholds"] if calibration is not None else {}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    alarm_rule = cfg["evaluation"].get("alarm_rule", "argmax_and_threshold")
    visibility = {"frames": 0, "mae": 0.0, "intersection": 0, "union": 0}
    for record in tqdm(selected, desc=f"Evaluate {label}"):
        d = load_cached(record)
        true_opacity = smoke_opacity(d["rgb"], severity) if corruption in SMOKE_KINDS else np.zeros(d["rgb"].shape[:2], np.float32)
        d["rgb"] = corrupt_rgb(d["rgb"], corruption, severity)
        d["ir"], d["valid"] = corrupt_thermal(d["ir"], d["valid"], corruption, severity)
        if corruption == "thermal_off":  # missing-modality test
            d["reliability"] = np.float32(0.0)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        small, predicted_opacity = predict_tiled(model, d, cfg, device, with_opacity=True)
        if predicted_opacity is not None:
            # Does the visibility head find the TEST smoke (a generator it never saw)? Working grid; 0 = no smoke.
            visibility["frames"] += 1
            visibility["mae"] += float(np.abs(predicted_opacity - true_opacity).mean())
            visibility["intersection"] += int(((predicted_opacity > 0.3) & (true_opacity > 0.3)).sum())
            visibility["union"] += int(((predicted_opacity > 0.3) | (true_opacity > 0.3)).sum())
        if device.type == "cuda":
            torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        elapsed += seconds
        width, height = record["width"], record["height"]
        probs = np.stack([cv2.resize(p, (width, height), interpolation=cv2.INTER_LINEAR) for p in small])
        probs /= np.maximum(probs.sum(0, keepdims=True), 1e-8)
        pred = probs.argmax(0).astype(np.uint8)
        truth = read_mask(record["mask"], height, width)
        cm = confusion_matrix(truth, pred)
        full_cm += cm
        # Fixed reference footprint, identical across RGB/provided/XoFTR experiments.
        reference = supplied_homography(record["homography"], record["frame"])
        footprint = cv2.warpPerspective(np.ones((record["ir_height"], record["ir_width"]), np.uint8),
                                        reference, (width, height), flags=cv2.INTER_NEAREST).astype(bool)
        footprint_cm += confusion_matrix(truth, pred, footprint)
        report = read_json(record["registration"])
        failures += int(not report["accepted"])
        metrics = summarize(cm)
        row = {"id": record["id"], "clip": record["clip"], "seconds": seconds,
               "mIoU": metrics["mIoU"], "macro_F1": metrics["macro_F1"],
               "registration_accepted": report["accepted"], "registration_reliability": report["reliability"]}
        detections = {}
        for i, name in enumerate(CLASSES):
            row[name + "_pct"] = float((pred == i).mean() * 100)
            row[name + "_IoU"] = metrics["per_class"][name]["IoU"]
            if i < 2:
                pr[name].update(probs[i], truth == i)
                threshold = thresholds.get(name, cfg["evaluation"]["alarm_probability"])
                raised = probs[i] >= threshold if alarm_rule == "threshold" else (pred == i) & (probs[i] >= threshold)
                regions = components(raised, probs[i], cfg["evaluation"]["alarm_min_pixels"])
                detections[name] = regions
                truth_regions = components(truth == i, np.ones_like(probs[i]), cfg["evaluation"]["alarm_min_pixels"])
                frame_cm[name][int(bool(truth_regions)), int(bool(regions))] += 1
        if save_outputs:
            dest = output / "predictions" / record["id"]
            dest.mkdir(parents=True, exist_ok=True)
            # Export dataset IDs 1..5, not colour values and not internal 0..4 IDs.
            Image.fromarray(pred + 1).save(dest / "labels.png")
            colour = np.asarray(COLORS, np.uint8)[pred]
            Image.fromarray(colour).save(dest / "colour.png")
            uncertainty = -(probs * np.log(np.maximum(probs, 1e-8))).sum(0) / np.log(5)
            Image.fromarray(np.uint8(np.clip(uncertainty * 255, 0, 255))).save(dest / "uncertainty.png")
            if predicted_opacity is not None:   # where the model believes smoke hides the RGB (working grid)
                Image.fromarray(np.uint8(np.clip(predicted_opacity * 255, 0, 255))).save(dest / "visibility_opacity.png")
            if cfg["evaluation"]["save_overlays"]:
                original = corrupt_rgb(read_rgb(record["rgb"]), corruption, severity)
                Image.fromarray(np.uint8(0.6 * original + 0.4 * colour)).save(dest / "overlay.jpg", quality=90)
            if cfg["evaluation"]["save_probabilities"]:
                np.savez_compressed(dest / "probabilities.npz", probabilities=probs.astype(np.float16))
            anomaly, info = anomaly_candidates(read_rgb(record["ir"]), cfg["anomaly"])
            if anomaly is not None:
                Image.fromarray(anomaly * 255).save(dest / "anomaly_native_ir.png")
                if report["accepted"]:
                    projected = cv2.warpPerspective(anomaly, np.asarray(report["matrix"]), (width, height), flags=cv2.INTER_NEAREST).astype(bool)
                    Image.fromarray(projected.astype(np.uint8) * 255).save(dest / "anomaly_rgb.png")
                    info["associated_predicted_class_pixels"] = {n: int(((pred == i) & projected).sum()) for i, n in enumerate(CLASSES)}
                else:
                    info["association"] = "unavailable_registration_failed"
            write_json(dest / "regions.json", {"regions": detections, "anomaly": info,
                       "class_percentages": {n: row[n + "_pct"] for n in CLASSES},
                       "registration": report, "semantic_unknown_is_not_uncertainty": True})
        rows.append(row)
    curves = {name: curve.result() for name, curve in pr.items()}
    result = {"full_rgb": summarize(full_cm), "supplied_reference_footprint": summarize(footprint_cm),
              # Pixels the thermal camera does not see: fusion cannot help there (RGB only).
              "outside_reference_footprint": summarize(full_cm - footprint_cm),
              # Pixel recall / precision when a pixel is called a class as soon as its probability reaches the
              # calibrated threshold (the detection operating point; argmax scores are in full_rgb).
              "operating_point": {n: operating_point(curves[n], thresholds.get(n, cfg["evaluation"]["alarm_probability"]))
                                  for n in CLASSES[:2]},
              "alarm_rule": alarm_rule,
              "visibility_estimation": None if not visibility["frames"] else {
                  "frames": visibility["frames"], "mean_abs_error": visibility["mae"] / visibility["frames"],
                  "smoke_IoU_at_0.3": visibility["intersection"] / visibility["union"] if visibility["union"] else None,
                  "reference": "test-time smoke opacity (smoke kinds) or 0 (no smoke), working grid"},
              "frames": len(selected), "registration_unavailable_frames": failures,
              "segmentation_seconds_per_frame": elapsed / len(selected),
              "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
              "checkpoint": str(checkpoint), "split": split, "working_long_side": cfg["data"]["working_long_side"],
              "scored_grid": "original RGB mask grid", "corruption": corruption, "severity": severity,
              "alarm_thresholds": {n: thresholds.get(n, cfg["evaluation"]["alarm_probability"]) for n in CLASSES[:2]},
              "threshold_source": "validation calibration" if calibration is not None else "configured default; not calibrated",
              "frame_detection": {n: binary_summary(m) for n, m in frame_cm.items()},
              "notes": ["No test labels influence prediction or thresholds.",
                        "Dice and pixel F1 are equivalent under the same aggregation.",
                        "Entropy is an uncertainty heuristic, not calibrated correctness probability.",
                        "Timing excludes cached XoFTR registration and export IO."]}
    write_json(output / "metrics.json", result)
    for name, curve in curves.items():
        write_json(output / f"{name}_pr.json", curve)
    with (output / "per_image.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savetxt(output / "confusion_matrix.csv", full_cm, delimiter=",", fmt="%d")
    save_confusion(full_cm, output / "confusion_matrix.png")
    write_json(output / "class_mapping.json", {str(i+1): n for i, n in enumerate(CLASSES)})
    print(f"mIoU={result['full_rgb']['mIoU']:.4f}; macro-F1={result['full_rgb']['macro_F1']:.4f}; saved {output}")
    return output


def operating_point(curve, threshold):
    """Pixel recall / precision of 'probability >= threshold' read off a BinaryPR curve (bins of 1/(bins-1))."""
    if curve["approximate_average_precision"] is None:
        return {"threshold": threshold, "recall": None, "precision": None}
    k = int(round((1 - threshold) * (curve["bins"] - 1)))
    k = min(max(k, 0), curve["bins"] - 1)
    return {"threshold": threshold, "recall": curve["recall"][k], "precision": curve["precision"][k]}


def choose_threshold(curve, objective="f1", min_precision=0.3):
    """Alarm threshold from a VALIDATION PR curve.
    f1                  : the threshold with the best pixel F1 (original rule).
    recall_at_precision : the threshold with the highest recall whose precision is still >= min_precision
                          (a missed fire is the costly error); falls back to best F1 if no threshold qualifies."""
    p, r = np.array(curve["precision"], float), np.array(curve["recall"], float)
    if objective == "recall_at_precision":
        ok = np.flatnonzero(p >= min_precision)
        if ok.size:
            best = ok[np.argmax(r[ok])]
            return float(curve["threshold"][int(best)])
    f1 = 2 * p * r / np.maximum(p + r, 1e-8)
    return float(curve["threshold"][int(f1.argmax())])


def binary_summary(cm):
    tn, fp, fn, tp = map(int, cm.ravel())
    return {"TN": tn, "FP": fp, "FN": fn, "TP": tp,
            "precision": tp/(tp+fp) if tp+fp else None,
            "recall": tp/(tp+fn) if tp+fn else None,
            "F1": 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
            "definition": "frame contains a class component of at least alarm_min_pixels; not object-level detection AP"}


def calibrate(cfg, records, checkpoint=None):
    # Select pixel thresholds from validation PR curves only. Region-size rule remains configured.
    output = evaluate(cfg, records, checkpoint=checkpoint, split="val", output_suffix="_calibration", save_outputs=False, use_calibrated=False)
    thresholds = {}
    ev = cfg["evaluation"]
    objective, floor = ev.get("calibration_objective", "f1"), ev.get("calibration_min_precision", 0.3)
    for name in CLASSES[:2]:
        curve = read_json(output / f"{name}_pr.json")
        if curve["approximate_average_precision"] is None:
            raise ValueError(f"No {name} positives in validation; cannot calibrate its threshold")
        thresholds[name] = choose_threshold(curve, objective, floor)
    checkpoint = Path(checkpoint) if checkpoint else run_dir(cfg) / "best.pt"
    description = ("maximum approximate pixel F1" if objective == "f1"
                   else f"highest approximate pixel recall with precision >= {floor}")
    write_json(run_dir(cfg) / "alarm_thresholds.json", {"thresholds": thresholds, "source_split": "val", "checkpoint_sha256": file_sha(checkpoint),
               "objective": f"{description}; alarm rule '{ev.get('alarm_rule', 'argmax_and_threshold')}' and "
                            "region-size filter applied subsequently"})
    return thresholds
