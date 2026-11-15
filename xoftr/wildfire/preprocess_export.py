"""Save the pre-processed (aligned) inputs of every image pair to the results folder."""
from pathlib import Path

import numpy as np
from PIL import Image

from .common import read_json, retry_io, write_json
from .dataset import load_cached, thermal_representation


def export_preprocessed(cfg, record, signature, force=False):
    destination = Path(cfg["output_root"]) / "preprocessed" / signature / record["id"]
    done = destination / "info.json"
    if not force and done.is_file():
        return destination
    d = load_cached(record)
    rgb, ir, valid = d["rgb"], d["ir"], d["valid"].astype(bool)
    overlay = rgb.copy()
    overlay[valid] = np.uint8(0.5 * rgb[valid] + 0.5 * ir[valid])
    def action():
        destination.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb).save(destination / "rgb.jpg", quality=90)
        Image.fromarray(ir).save(destination / "thermal_aligned.jpg", quality=92)
        Image.fromarray(thermal_representation(ir, "gray_clahe")).save(destination / "thermal_gray_clahe_gradient.jpg", quality=92)
        Image.fromarray(valid.astype(np.uint8) * 255).save(destination / "thermal_valid_mask.png")
        Image.fromarray(overlay).save(destination / "alignment_overlay.jpg", quality=90)
    retry_io(action)
    report = read_json(record["registration"])
    write_json(done, {"sample_id": record["id"], "split": record["split"], "size_wh": [int(rgb.shape[1]), int(rgb.shape[0])],
                      "registration_method": report.get("method"), "registration_accepted": report.get("accepted"),
                      "registration_reason": report.get("reason"), "reliability": float(d["reliability"]),
                      "homography_ir_to_rgb_original_pixels": report.get("matrix"),
                      "files": {"rgb.jpg": "RGB at working resolution", "thermal_aligned.jpg": "thermal warped into the RGB frame",
                                "thermal_gray_clahe_gradient.jpg": "channels = grayscale, CLAHE, gradient (gray_clahe option)",
                                "thermal_valid_mask.png": "white where aligned thermal data exists",
                                "alignment_overlay.jpg": "50/50 blend inside the thermal footprint"}})
    return destination
