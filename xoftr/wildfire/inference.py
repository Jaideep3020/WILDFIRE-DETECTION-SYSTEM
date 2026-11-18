from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .dataset import image_tensor, model_inputs


def tile_starts(length, tile, stride):
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


@torch.inference_mode()
def predict_tiled(model, data, cfg, device, with_opacity=False):
    """Class probabilities (5, H, W) on the working grid from overlapping tiles.

    Every tile goes through dataset.model_inputs, the same preprocessing as training (haze cue from the raw RGB, RGB
    CLAHE if switched on, thermal representation). with_opacity=True also returns the predicted smoke opacity (H, W)
    of a cmx_vis model (None for other models), stitched like the probabilities.
    """
    rgb, ir, valid = data["rgb"], data["ir"], data["valid"]
    h, w = rgb.shape[:2]
    tile, stride = cfg["data"]["crop_size"], cfg["data"]["stride"]
    ph, pw = max(0, tile-h), max(0, tile-w)
    rgb = np.pad(rgb, ((0, ph), (0, pw), (0, 0)), mode="edge")
    ir = np.pad(ir, ((0, ph), (0, pw), (0, 0)))
    valid = np.pad(valid, ((0, ph), (0, pw)))
    shape = rgb.shape[:2]
    total = np.zeros((5, *shape), np.float32)
    count = np.zeros(shape, np.float32)
    opacity_total = np.zeros(shape, np.float32) if with_opacity else None
    has_opacity = False
    reliability = torch.tensor([float(data["reliability"])], device=device)
    model.eval()
    for y in tile_starts(shape[0], tile, stride):
        for x in tile_starts(shape[1], tile, stride):
            tile_rgb, tile_ir, haze = model_inputs(rgb[y:y+tile, x:x+tile], ir[y:y+tile, x:x+tile], cfg)
            r = image_tensor(tile_rgb)[None].to(device)
            t = image_tensor(tile_ir)[None].to(device)
            v = torch.from_numpy(valid[y:y+tile, x:x+tile].astype(np.float32))[None, None].to(device)
            z = torch.from_numpy(haze)[None, None].to(device)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda" and cfg["training"]["amp"]):
                logits, aux = model(r, t, v, reliability, haze=z, return_aux=True)
            probability = logits.float().softmax(1)[0].cpu().numpy()
            total[:, y:y+tile, x:x+tile] += probability
            count[y:y+tile, x:x+tile] += 1
            if with_opacity and aux.get("opacity_logits") is not None:
                has_opacity = True
                o = F.interpolate(aux["opacity_logits"].float(), size=(tile, tile), mode="bilinear", align_corners=False)
                opacity_total[y:y+tile, x:x+tile] += torch.sigmoid(o)[0, 0].cpu().numpy()
    if np.any(count == 0):
        raise RuntimeError("Tiling left uncovered pixels")
    probabilities = (total / count[None])[:, :h, :w]
    if not with_opacity:
        return probabilities
    return probabilities, ((opacity_total / count)[:h, :w] if has_opacity else None)
