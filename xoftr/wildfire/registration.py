from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm.auto import tqdm

from .common import PROJECT, XOFTR_METHODS, digest, file_sha, read_json, select_device, write_json
from .dataset import frame_number, read_rgb, read_mask, supplied_homography, resize_shape


class XoFTRMatcher:
    def __init__(self, cfg):
        # Do not use upstream DataIOWrapper: its constructor globally disables gradients.
        sys.path.insert(0, str(PROJECT / "vendor" / "xoftr"))
        from src.xoftr import XoFTR
        from src.config.default import get_cfg_defaults
        def lower(value):
            return {k.lower(): lower(v) for k, v in value.items()} if hasattr(value, "items") else value
        self.device = select_device(cfg)
        self.options = cfg["registration"]
        checkpoint = Path(self.options["checkpoint"])
        if not checkpoint.is_file():
            raise FileNotFoundError(f"XoFTR checkpoint missing: {checkpoint}; run bootstrap.py")
        self.model = XoFTR(lower(get_cfg_defaults(inference=True))["xoftr"])
        # Trusted upstream checkpoint, loaded on CPU, never execute arbitrary user checkpoints.
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.model.load_state_dict(state["state_dict"], strict=True)
        self.model.eval().to(self.device)
        self.model.requires_grad_(False)

    def tensor(self, image, modality="rgb"):
        h, w = image.shape[:2]
        gray = matching_gray(image, modality, self.options["clahe"])
        scale = self.options["resize"] / max(h, w)
        nw = max(8, round(w * scale) // 8 * 8)
        nh = max(8, round(h * scale) // 8 * 8)
        resized = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA)
        tensor = torch.from_numpy(resized).float()[None, None].to(self.device) / 255
        return tensor, np.array([w / nw, h / nh], np.float32)

    @torch.inference_mode()
    def __call__(self, rgb, ir):
        a, scale_a = self.tensor(rgb, "rgb")
        b, scale_b = self.tensor(ir, "thermal")
        data = {"image0": a, "image1": b}
        self.model(data)
        return (data["mkpts0_f"].cpu().numpy() * scale_a,
                data["mkpts1_f"].cpu().numpy() * scale_b,
                data["mconf_f"].cpu().numpy())


def matching_gray(image, modality, clahe):
    """Grey image fed to XoFTR. clahe: False (none), True/"both" (both images) or "rgb" (RGB only: the thermal image
    is matched as recorded, its palette is not contrast-stretched)."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    if clahe in (True, "both") or (clahe == "rgb" and modality == "rgb"):
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    return gray


def landmark_points(homography_path, frame):
    """Hand-clicked control points (IR px, RGB px) of the frame range that contains `frame`, from points.json next to
    homography.json. Returns None for ranges fitted from the operator's adjusted overlay (a generated 6 x 4 grid of 24
    points, fit error ~0 by construction): those points are not independent of the supplied homography, so they
    cannot measure alignment error."""
    from .dataset import frame_number
    points = Path(homography_path).with_name("points.json")
    if not points.exists():
        return None
    number = frame_number(frame)
    supplied = {s["frame_start"]: s for s in read_json(homography_path)["subsets"]}
    for subset in read_json(points)["subsets"]:
        if frame_number(subset["frame_start"]) <= number <= frame_number(subset["frame_end"]):
            fit = supplied.get(subset["frame_start"], {})
            grid = len(subset["correspondences"]) == 24 and (fit.get("rmse_px") or 0.0) < 0.05
            if grid or len(subset["correspondences"]) < 4:
                return None
            ir = np.float32([c["ir"] for c in subset["correspondences"]])
            rgb = np.float32([c["rgb"] for c in subset["correspondences"]])
            return ir, rgb
    return None


def control_point_error(H, landmarks):
    """Median distance (RGB px) between H(IR landmark) and the clicked RGB landmark, or None."""
    if H is None or landmarks is None:
        return None
    ir, rgb = landmarks
    projected = cv2.perspectiveTransform(ir[None].astype(np.float64), np.asarray(H, np.float64))[0]
    error = np.linalg.norm(projected - rgb, axis=1)
    return float(np.median(error)) if np.isfinite(error).all() else None


def coverage(points, width, height):
    return float(cv2.contourArea(cv2.convexHull(points.astype(np.float32))) / (width * height)) if len(points) >= 3 else 0.0


def warp_is_plausible(H, rgb_shape, ir_shape):
    if H is None or not np.isfinite(H).all() or np.linalg.matrix_rank(H) < 3:
        return False
    ih, iw = ir_shape[:2]
    rh, rw = rgb_shape[:2]
    corners = np.float32([[0, 0], [iw-1, 0], [iw-1, ih-1], [0, ih-1]])
    denominators = np.c_[corners, np.ones(4)] @ H[2]
    if np.any(np.abs(denominators) < 1e-8) or not (np.all(denominators > 0) or np.all(denominators < 0)):
        return False
    warped = cv2.perspectiveTransform(corners[None], H)[0]
    if not np.isfinite(warped).all() or not cv2.isContourConvex(warped):
        return False
    if cv2.contourArea(warped, oriented=True) <= 0:
        return False  # Reject reflected/folded mappings.
    area_fraction = cv2.contourArea(warped) / (rh * rw)
    if not 0.005 <= area_fraction <= 4.0:
        return False
    # A small raster footprint is stable even when polygon edges are coincident
    # to floating-point precision (intersectConvexConvex can fail in that case).
    scale = min(1.0, 256 / max(rh, rw))
    sw, sh = max(1, round(rw * scale)), max(1, round(rh * scale))
    S = np.diag([sw / rw, sh / rh, 1.0])
    footprint = cv2.warpPerspective(np.ones((ih, iw), np.uint8), S @ H, (sw, sh), flags=cv2.INTER_NEAREST)
    return float(footprint.mean()) > 0.005


def estimate_homography(rgb_points, ir_points, rgb_shape, ir_shape, options):
    details = {"accepted": False, "matches": len(rgb_points), "inliers": 0,
               "inlier_ratio": 0.0, "coverage": 0.0, "median_error_px": None, "reliability": 0.0}
    if len(rgb_points) < options["min_matches"]:
        details["reason"] = "insufficient_matches"
        return None, details
    # Destination units are ORIGINAL RGB pixels, not matching-image pixels.
    H, inliers = cv2.findHomography(ir_points, rgb_points, cv2.USAC_MAGSAC,
                                  options["ransac_threshold_px"], maxIters=10000, confidence=0.999)
    if H is None or inliers is None:
        details["reason"] = "homography_fit_failed"
        return None, details
    keep = inliers.ravel().astype(bool)
    if not keep.any():
        details["reason"] = "no_inliers"
        return None, details
    projected = cv2.perspectiveTransform(ir_points[keep][None].astype(np.float32), H)[0]
    error = float(np.median(np.linalg.norm(projected - rgb_points[keep], axis=1)))
    cov = min(coverage(rgb_points[keep], rgb_shape[1], rgb_shape[0]),
              coverage(ir_points[keep], ir_shape[1], ir_shape[0]))
    ratio = float(keep.mean())
    accepted = (int(keep.sum()) >= options["min_inliers"] and ratio >= options["min_inlier_ratio"]
                and cov >= options["min_coverage"] and error <= options["max_median_error_px"]
                and warp_is_plausible(H, rgb_shape, ir_shape))
    reliability = ratio * min(1.0, cov / 0.15) * np.exp(-error / options["max_median_error_px"]) if accepted else 0.0
    details.update(accepted=bool(accepted), inliers=int(keep.sum()), inlier_ratio=ratio,
                   coverage=cov, median_error_px=error, reliability=float(reliability),
                   reason="accepted" if accepted else "quality_gate_rejected")
    return H, details


def compare_transforms(H, reference, ir_shape):
    """Disagreement, NOT ground-truth error: supplied homographies are approximate."""
    ih, iw = ir_shape[:2]
    xx, yy = np.meshgrid(np.linspace(0, iw-1, 8), np.linspace(0, ih-1, 6))
    points = np.float32(np.stack([xx.ravel(), yy.ravel()], axis=1))[None]
    a, b = cv2.perspectiveTransform(points, H), cv2.perspectiveTransform(points, reference)
    return float(np.median(np.linalg.norm(a - b, axis=-1)))


def range_key(record):
    """(clip, homography-range) group: frames that share one supplied homography."""
    number = frame_number(record["frame"])
    for index, subset in enumerate(read_json(record["homography"])["subsets"]):
        if frame_number(subset["frame_start"]) <= number <= frame_number(subset["frame_end"]):
            return f"{Path(record['homography']).parent.parent}#{index}"
    return f"{record['id']}#none"


def match_cache_dir(cfg, rgb_corruption="none", severity=0.0):
    """Raw XoFTR matches depend only on weights, matching resolution, CLAHE and the images, so they are shared by
    xoftr / xoftr_fallback / xoftr_pooled. Stored with the results (small files), so matching is not repeated."""
    return Path(cfg["output_root"]) / "match_cache" / digest({"weights": file_sha(cfg["registration"]["checkpoint"]),
        "resize": cfg["registration"]["resize"], "clahe": cfg["registration"]["clahe"],
        "corruption": rgb_corruption, "severity": severity})


def ensure_matches(cfg, records, force=False, rgb_corruption="none", severity=0.0):
    """Run XoFTR on every record whose matches are not cached yet; returns (match_file, load_matches)."""
    from .dataset import corrupt_rgb
    match_cache = match_cache_dir(cfg, rgb_corruption, severity)
    match_cache.mkdir(parents=True, exist_ok=True)

    def match_file(record):
        return match_cache / (record["id"] + ".npz")

    def load_matches(record):
        with np.load(match_file(record), allow_pickle=False) as z:
            return z["rgb"], z["ir"], z["confidence"]

    matcher = None
    for record in tqdm(records, desc="XoFTR matching pairs"):
        if not force and match_file(record).exists():
            continue
        if matcher is None:
            matcher = XoFTRMatcher(cfg)
        rgb = corrupt_rgb(read_rgb(record["rgb"]), rgb_corruption, severity)
        a, b, confidence = matcher(rgb, read_rgb(record["ir"]))
        tmp = match_file(record).with_suffix(".tmp.npz")
        np.savez_compressed(tmp, rgb=a, ir=b, confidence=confidence)
        tmp.replace(match_file(record))
    del matcher
    return match_file, load_matches


def pooled_estimates(cfg, records, load_matches):
    """xoftr_pooled: one homography per supplied frame range, fitted to the matches of ALL its frames."""
    groups, pooled = {}, {}
    for record in records:
        if record["sync_gap_s"] <= cfg["registration"]["max_sync_gap_s"]:
            groups.setdefault(range_key(record), []).append(record)
    for key, members in tqdm(groups.items(), desc="Pooled homographies"):
        parts = [load_matches(r) for r in members]
        a = np.concatenate([p[0] for p in parts]) if parts else np.zeros((0, 2), np.float32)
        b = np.concatenate([p[1] for p in parts]) if parts else np.zeros((0, 2), np.float32)
        first = members[0]
        H, report = estimate_homography(a, b, (first["height"], first["width"]),
                                        (first["ir_height"], first["ir_width"]), cfg["registration"])
        report["pooled_frames"] = len(members)
        pooled[key] = (H, report)
    return pooled


def register_record(cfg, record, load_matches=None, pooled=None):
    """The IR->RGB homography (original pixels) chosen for one record and its report (no image is warped)."""
    method = cfg["registration"]["method"]
    rgb_shape, ir_shape = (record["height"], record["width"]), (record["ir_height"], record["ir_width"])
    reference = supplied_homography(record["homography"], record["frame"])
    if method in XOFTR_METHODS:
        if method == "xoftr_pooled":
            H, report = (pooled or {}).get(range_key(record), (None, {"accepted": False, "reliability": 0.0,
                                                                     "reason": "no_pooled_estimate"}))
            report = dict(report)
        else:
            a, b, _ = load_matches(record)
            H, report = estimate_homography(a, b, rgb_shape, ir_shape, cfg["registration"])
        if H is not None:
            disagreement = compare_transforms(H, reference, ir_shape)
            report["reference_disagreement_px"] = disagreement if np.isfinite(disagreement) else None
        if method in ("xoftr_fallback", "xoftr_pooled") and not report["accepted"] \
                and warp_is_plausible(reference, rgb_shape, ir_shape):
            # Explicit, recorded fallback to the dataset's own homography (never silent).
            report["xoftr_reason"] = report.get("reason")
            H = reference
            report.update(accepted=True, reliability=0.5, reason="fallback_supplied_homography", fallback=True)
    elif method == "provided":
        H = reference
        accepted = warp_is_plausible(H, rgb_shape, ir_shape)
        report = {"accepted": accepted, "reliability": float(accepted), "reason": "supplied_homography"}
    else:
        H = None
        report = {"accepted": False, "reliability": 0.0, "reason": "rgb_baseline"}
    landmarks = landmark_points(record["homography"], record["frame"])
    report.update(method=method, sync_gap_s=record["sync_gap_s"], matrix=H.tolist() if H is not None else None,
                  landmark_points=None if landmarks is None else int(len(landmarks[0])),
                  control_point_error_px=control_point_error(H, landmarks),
                  supplied_control_point_error_px=control_point_error(reference, landmarks))
    if record["sync_gap_s"] > cfg["registration"]["max_sync_gap_s"]:
        report.update(accepted=False, reliability=0.0, reason="synchronization_gap")
    if cfg["registration"].get("trust", "quality") == "verified":
        report["quality_score"] = report["reliability"]
        report["reliability"] = 1.0 if report["accepted"] else 0.0
    return H, report


def alignment_reports(cfg, records, rgb_corruption="none", severity=0.0):
    """Reports of every record for the configured registration method, without building the image cache
    (used to compare alignment options quickly; matches are computed and cached if missing)."""
    load_matches, pooled = None, None
    if cfg["registration"]["method"] in XOFTR_METHODS:
        _, load_matches = ensure_matches(cfg, records, rgb_corruption=rgb_corruption, severity=severity)
        if cfg["registration"]["method"] == "xoftr_pooled":
            pooled = pooled_estimates(cfg, records, load_matches)
    return [register_record(cfg, r, load_matches, pooled)[1] for r in records]


def prepare_cache(cfg, records, force=False, rgb_corruption="none", severity=0.0):
    from .dataset import corrupt_rgb
    method = cfg["registration"]["method"]
    uses_xoftr = method in XOFTR_METHODS
    checkpoint_hash = file_sha(cfg["registration"]["checkpoint"]) if uses_xoftr else None
    # Include source metadata/content stamps so caches cannot silently cross dataset revisions.
    source_stamp = [{"id": r["id"], "files": r.get("source_hashes") or
                    {key: file_sha(r[key]) for key in ("rgb", "ir", "mask", "homography")}} for r in records]
    registration_options = {k: v for k, v in cfg["registration"].items() if k != "checkpoint"}
    signature = digest({"version": 3, "registration": registration_options, "weights": checkpoint_hash,
                        "longest": cfg["data"]["working_long_side"], "sources": source_stamp,
                        "corruption": rgb_corruption, "severity": severity})
    cache = Path(cfg["cache_root"]) / "prepared" / signature
    cache.mkdir(parents=True, exist_ok=True)
    match_file, load_matches, pooled = None, None, {}
    if uses_xoftr:
        match_file, load_matches = ensure_matches(cfg, records, force, rgb_corruption, severity)
        if method == "xoftr_pooled":
            pooled = pooled_estimates(cfg, records, load_matches)

    prepared, exported, preprocessed = [], [], False
    for record in tqdm(records, desc=f"Prepare {method} registration"):
        item = dict(record)
        npz_path, report_path = cache / (item["id"] + ".npz"), cache / (item["id"] + ".json")
        if force or not npz_path.exists() or not report_path.exists():
            rgb, ir = read_rgb(item["rgb"]), read_rgb(item["ir"])
            rgb = corrupt_rgb(rgb, rgb_corruption, severity)
            label = read_mask(item["mask"], rgb.shape[0], rgb.shape[1])
            H, report = register_record(cfg, item, load_matches, pooled)
            nh, nw = resize_shape(*rgb.shape[:2], cfg["data"]["working_long_side"])
            ir_warp = np.zeros((nh, nw, 3), np.uint8)
            valid = np.zeros((nh, nw), np.uint8)
            if report["accepted"]:
                S = np.diag([nw / rgb.shape[1], nh / rgb.shape[0], 1.0])
                ir_warp = cv2.warpPerspective(ir, S @ H, (nw, nh), flags=cv2.INTER_LINEAR)
                # Linear support then erode prevents partially padded interpolation edges being valid.
                support = cv2.warpPerspective(np.ones(ir.shape[:2], np.float32), S @ H, (nw, nh))
                valid = cv2.erode((support > 0.999).astype(np.uint8), np.ones((3, 3), np.uint8))
            tmp = npz_path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, rgb=cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA),
                                ir=ir_warp, valid=valid,
                                label=cv2.resize(label, (nw, nh), interpolation=cv2.INTER_NEAREST),
                                reliability=np.float32(report["reliability"]))
            tmp.replace(npz_path)
            write_json(report_path, report)
        item.update(cache=str(npz_path.resolve()), registration=str(report_path.resolve()))
        if uses_xoftr and cfg.get("exports", {}).get("save_matching_pairs", True):
            from .match_export import export_matches
            export_matches(cfg, item, signature, match_file(item), report_path,
                           corruption=rgb_corruption, severity=severity, force=force)
            exported.append({"id": item["id"], "split": item["split"], "folder": item["id"]})
        if rgb_corruption == "none" and cfg.get("exports", {}).get("save_preprocessed", True):
            from .preprocess_export import export_preprocessed
            export_preprocessed(cfg, item, signature, force=force)
            preprocessed = True
        prepared.append(item)
    if preprocessed:
        write_json(Path(cfg["output_root"]) / "preprocessed" / signature / "index.json",
                   {"cache_signature": signature, "method": method, "weights": cfg["registration"].get("weights", "pretrained"),
                    "matching_clahe": cfg["registration"]["clahe"], "working_long_side": cfg["data"]["working_long_side"],
                    "samples": len(prepared)})
    if exported:
        write_json(Path(cfg["output_root"]) / "matching_pairs" / signature / "index.json",
                   {"cache_signature": signature, "samples": exported, "method": method,
                    "weights": cfg["registration"].get("weights", "pretrained"), "clahe": cfg["registration"]["clahe"],
                    "coordinate_system": "original RGB and thermal pixel coordinates",
                    "corruption": rgb_corruption, "severity": severity})
    write_json(cache / "manifest.json", prepared)
    write_json(Path(cfg["cache_root"]) / f"prepared_{cfg['split']}.json",
               {"signature": signature, "manifest": str((cache / 'manifest.json').resolve()),
                "registration_config": cfg["registration"], "working_long_side": cfg["data"]["working_long_side"],
                "corruption": rgb_corruption, "severity": severity})
    return prepared


def registration_summary(prepared):
    """Aggregate registration quality for one prepared set (all frames)."""
    reports = [read_json(r["registration"]) for r in prepared]
    for record, report in zip(prepared, reports):
        if "control_point_error_px" not in report:     # caches written before this metric existed
            landmarks = landmark_points(record["homography"], record["frame"])
            report["control_point_error_px"] = control_point_error(report.get("matrix"), landmarks)
            report["supplied_control_point_error_px"] = control_point_error(
                supplied_homography(record["homography"], record["frame"]), landmarks)
    return summarize_reports(reports)


def summarize_reports(reports):
    """Alignment quality of a list of per-frame registration reports."""
    disagreement = [r["reference_disagreement_px"] for r in reports if r.get("reference_disagreement_px") is not None]
    own = [r for r in reports if r["accepted"] and not r.get("fallback")]
    own_disagreement = [r["reference_disagreement_px"] for r in own if r.get("reference_disagreement_px") is not None]

    def median(values):
        values = [v for v in values if v is not None]
        return float(np.median(values)) if values else None

    # Error at hand-clicked landmarks, on the frames where this method's own estimate was used and landmarks exist,
    # next to the supplied homography's error on the SAME frames (a like-for-like comparison).
    with_points = [r for r in own if r.get("control_point_error_px") is not None]
    return {"frames": len(reports), "accepted": sum(r["accepted"] for r in reports),
            "accepted_without_fallback": len(own), "fallback_to_supplied": sum(bool(r.get("fallback")) for r in reports),
            "rejected_sync_gap": sum(r.get("reason") == "synchronization_gap" for r in reports),
            "median_inliers": float(np.median([r["inliers"] for r in own])) if own and "inliers" in own[0] else None,
            "median_disagreement_with_supplied_px": float(np.median(disagreement)) if disagreement else None,
            "p90_disagreement_with_supplied_px": float(np.percentile(disagreement, 90)) if disagreement else None,
            "median_disagreement_accepted_only_px": median(own_disagreement),
            "frames_with_landmarks_scored": len(with_points),
            "median_control_point_error_px": median([r["control_point_error_px"] for r in with_points]),
            "median_supplied_control_point_error_px": median([r["supplied_control_point_error_px"] for r in with_points])}


def prepared_records(cfg):
    pointer = read_json(Path(cfg["cache_root"]) / f"prepared_{cfg['split']}.json")
    if pointer["registration_config"] != cfg["registration"] or pointer["working_long_side"] != cfg["data"]["working_long_side"]:
        raise ValueError("Prepared cache does not match configuration; rerun prepare")
    if pointer["corruption"] != "none":
        raise ValueError("Current cache is a corruption experiment; rerun prepare before training/evaluation")
    return read_json(pointer["manifest"])
