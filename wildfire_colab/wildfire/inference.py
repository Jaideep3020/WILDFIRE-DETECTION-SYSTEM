from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .dataset import image_tensor, thermal_representation


def tile_starts(length, tile, stride):
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


@torch.inference_mode()
def predict_tiled(model, data, cfg, device):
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
    reliability = torch.tensor([float(data["reliability"])], device=device)
    model.eval()
    for y in tile_starts(shape[0], tile, stride):
        for x in tile_starts(shape[1], tile, stride):
            r = image_tensor(rgb[y:y+tile, x:x+tile])[None].to(device)
            t = image_tensor(thermal_representation(ir[y:y+tile, x:x+tile], cfg["data"].get("thermal_repr", "color")))[None].to(device)
            v = torch.from_numpy(valid[y:y+tile, x:x+tile].astype(np.float32))[None, None].to(device)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda" and cfg["training"]["amp"]):
                logits = model(r, t, v, reliability)
            probability = logits.float().softmax(1)[0].cpu().numpy()
            total[:, y:y+tile, x:x+tile] += probability
            count[y:y+tile, x:x+tile] += 1
    if np.any(count == 0):
        raise RuntimeError("Tiling left uncovered pixels")
    return (total / count[None])[:, :h, :w]
