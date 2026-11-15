"""Optional intensity anomaly candidates, never an automatic fire-label override."""
import cv2
import numpy as np


def anomaly_candidates(ir_rgb, options):
    if not options["enabled"]:
        return None, {"available": False, "reason": "disabled"}
    representation = options["representation"]
    difference = np.max(ir_rgb.astype(np.int16), axis=2) - np.min(ir_rgb.astype(np.int16), axis=2)
    if representation != "verified_grayscale" or np.percentile(difference, 99) > 2:
        return None, {"available": False, "reason": "unverified_palette_or_non_grayscale; no temperature interpretation"}
    window = int(options["window"])
    if window < 3 or window % 2 != 1:
        raise ValueError("anomaly.window must be an odd integer >=3")
    gray = cv2.cvtColor(ir_rgb, cv2.COLOR_RGB2GRAY)
    median = cv2.medianBlur(gray, window)
    deviation = np.abs(gray.astype(np.int16) - median.astype(np.int16)).astype(np.uint8)
    # Spatial median of residual magnitudes is a robust local scale approximation.
    mad = cv2.medianBlur(deviation, window).astype(np.float32)
    contrast = gray.astype(np.float32) - median.astype(np.float32)
    score = contrast / np.maximum(1.4826 * mad, 1.0)
    candidate = ((score > options["z_threshold"]) & (contrast >= options["minimum_contrast"])).astype(np.uint8)
    n, components, stats, _ = cv2.connectedComponentsWithStats(candidate, 8)
    cleaned = np.zeros_like(candidate)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= options["minimum_region_pixels"]:
            cleaned[components == i] = 1
    return cleaned, {"available": True, "representation": representation,
                     "candidate_pixels_native_ir": int(cleaned.sum()), "interpretation": "intensity_anomaly_not_fire"}
