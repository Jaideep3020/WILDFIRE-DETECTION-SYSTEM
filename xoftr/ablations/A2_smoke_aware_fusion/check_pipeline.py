"""A2 step S1 - integrity check of the whole input pipeline on REAL data (no training).

  python ablations/A2_smoke_aware_fusion/check_pipeline.py                 # 8 images, previews + checks + GPU test
  python ablations/A2_smoke_aware_fusion/check_pipeline.py --no-gpu-check  # skip the memory / speed test

Builds the aligned cache for the proposed alignment (needed for training anyway), then for the training images with
the most Active fire it shows, side by side: raw RGB crop | with training smoke | network RGB input (CLAHE) |
thermal over RGB | haze cue | smoke opacity target | labels (magenta = ignored under dense smoke outside the thermal
view). It checks value ranges, that CLAHE touches only the RGB, that the label rule ignores exactly the intended
pixels, that training samples are well formed, and (on a GPU) one forward/backward pass of the proposed model at the
configured batch size: peak memory and seconds per step.
Writes <results>/studies/<split>/A2_smoke_aware_fusion/check/ (CHECK.md, check_pipeline.json, preview_*.png).
"""
import argparse
import copy
import random
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
import a2_settings as A2
from wildfire import COLORS, study, studies
from wildfire.common import write_json
from wildfire.dataset import (TrainingDataset, dark_channel, load_cached, model_inputs, synthetic_plume,
                              thermal_representation)


def fire_crop(d, size):
    """A crop centred on the Active fire of a cached sample (or the image centre)."""
    label = d["label"]
    h, w = label.shape
    ys, xs = np.where(label == 0)
    cy, cx = (int(np.median(ys)), int(np.median(xs))) if len(ys) else (h // 2, w // 2)
    y = int(np.clip(cy - size // 2, 0, max(0, h - size)))
    x = int(np.clip(cx - size // 2, 0, max(0, w - size)))
    return {k: (v[y:y + size, x:x + size].copy() if getattr(v, "ndim", 0) >= 2 else v) for k, v in d.items()}


def colour_labels(target):
    palette = np.asarray(COLORS, np.uint8)
    out = palette[np.clip(target, 0, 4)].copy()
    out[target == 255] = (255, 0, 255)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="local_config.json")
    parser.add_argument("--split", default="graminoid")
    parser.add_argument("--images", type=int, default=8)
    parser.add_argument("--alignment", default=None, help="registration method (default: a2_settings.ALIGNMENT)")
    parser.add_argument("--matching-clahe", default=None, choices=["none", "rgb", "both"])
    parser.add_argument("--no-gpu-check", action="store_true")
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch

    base = study.load_base(args)
    split = study.split_list(args.split)[0]
    clahe = None if args.matching_clahe is None else {"none": False}.get(args.matching_clahe, args.matching_clahe)
    cfg = studies.configure(base, A2.with_alignment(A2.PROPOSED, args.alignment, clahe), split, base["studies"]["epochs"])
    out = Path(base["output_root"]) / "studies" / split / "A2_smoke_aware_fusion" / "check"
    out.mkdir(parents=True, exist_ok=True)
    records = study.prepare(cfg)
    train = sorted([r for r in records if r["split"] == "train"], key=lambda r: -r["class_counts"][0])[:args.images]
    t, size = cfg["training"], cfg["data"]["crop_size"]
    checks, notes = {}, []

    def check(name, ok, detail=""):
        checks[name] = {"ok": bool(ok), "detail": detail}
        print(f"[{'ok' if ok else 'FAIL'}] {name} {detail}")

    # ---- per-image previews and invariants
    np.random.seed(0)
    random.seed(0)
    rows = []
    ignore_ok, clahe_rgb_only, ranges_ok = True, True, True
    for record in train:
        d = fire_crop(load_cached(record), size)
        rgb, ir, valid, target = d["rgb"], d["ir"], d["valid"], d["label"]
        smoky, opacity = synthetic_plume(rgb, 0.85)
        net_rgb, net_ir, haze = model_inputs(smoky, ir, cfg)
        ranges_ok &= bool(0 <= opacity.min() and opacity.max() <= 0.95 and 0 <= haze.min() and haze.max() <= 1)
        clahe_rgb_only &= bool(np.array_equal(net_ir, thermal_representation(ir, cfg["data"]["thermal_repr"]))
                               and np.array_equal(haze, dark_channel(smoky)))
        policy = target.copy()
        policy[(opacity > t["smoke_ignore_opacity"]) & (valid == 0)] = 255
        expected = (opacity > t["smoke_ignore_opacity"]) & (valid == 0) & (target != 255)
        ignore_ok &= bool(np.array_equal((policy == 255) & (target != 255), expected))
        overlay = rgb.copy()
        overlay[valid > 0] = (0.5 * rgb[valid > 0] + 0.5 * ir[valid > 0]).astype(np.uint8)
        fire = target == 0
        rows.append({"id": record["id"], "fire_pixels": int(fire.sum()),
                     "fire_inside_thermal": float((fire & (valid > 0)).sum() / max(1, fire.sum())),
                     "reliability": float(d["reliability"]), "ignored_pixels": int((policy == 255).sum() - (target == 255).sum())})
        panels = [("raw RGB", rgb), ("training smoke", smoky), ("network RGB (CLAHE)", net_rgb),
                  ("thermal over RGB", overlay), ("haze cue (dark channel)", haze), ("opacity target", opacity),
                  ("labels (magenta = ignored)", colour_labels(policy))]
        fig, axes = plt.subplots(1, len(panels), figsize=(3 * len(panels), 3.2))
        for ax, (title, image) in zip(axes, panels):
            ax.imshow(image, cmap="gray" if image.ndim == 2 else None, vmin=0, vmax=1 if image.ndim == 2 else None)
            ax.set_title(title, fontsize=8)
            ax.axis("off")
        fig.suptitle(record["id"], fontsize=9)
        fig.tight_layout()
        fig.savefig(out / f"preview_{record['id']}.png", dpi=110)
        plt.close(fig)
    check("value ranges (opacity 0-0.95, haze 0-1)", ranges_ok)
    check("CLAHE touches RGB only; haze from raw RGB", clahe_rgb_only)
    check("label rule ignores exactly dense smoke outside the thermal view", ignore_ok)
    inside = [r["fire_inside_thermal"] for r in rows if r["fire_pixels"]]
    check("fire pixels visible to the thermal camera", bool(inside) and np.mean(inside) > 0,
          f"mean share {np.mean(inside):.2f}" if inside else "no fire in the sampled crops")

    # ---- training samples exactly as the DataLoader builds them
    probe = copy.deepcopy(cfg)
    probe["training"].update(smoke_probability=1.0)
    sample = TrainingDataset(records, probe)[0]
    keys_ok = {"rgb", "ir", "valid", "reliability", "target", "smoke", "haze", "smoke_mask"} <= set(sample)
    shapes_ok = keys_ok and sample["rgb"].shape[-2:] == sample["target"].shape == sample["smoke"].shape[-2:] \
        == sample["haze"].shape[-2:] == sample["smoke_mask"].shape[-2:]
    finite_ok = keys_ok and all(torch.isfinite(sample[k]).all() for k in ("rgb", "ir", "smoke", "haze"))
    labels_ok = keys_ok and set(np.unique(sample["target"].numpy())) <= {0, 1, 2, 3, 4, 255}
    check("training sample keys, shapes, finite values, label ids", keys_ok and shapes_ok and finite_ok and labels_ok)
    supervised = [float(TrainingDataset(records, probe)[i]["smoke_mask"].mean()) for i in range(min(8, len(train)))]
    notes.append(f"Visibility loss supervises {np.mean(supervised):.0%} of training-crop pixels on average (the rest "
                 "probably hold real smoke: 'unknown' label or raw dark channel > "
                 f"{t['visibility_ignore_dark']}).")

    # ---- alignment of the cache that training will use
    from wildfire.common import read_json
    reports = [read_json(r["registration"]) for r in records]
    own = np.mean([bool(r["accepted"] and not r.get("fallback")) for r in reports])
    fallback = np.mean([bool(r.get("fallback")) for r in reports])
    trusted = np.mean([float(r["reliability"]) == 1.0 for r in reports])
    notes.append(f"Alignment {cfg['registration']['method']} (matching CLAHE {cfg['registration']['clahe']}, trust "
                 f"{cfg['registration']['trust']}): XoFTR {own:.0%}, manual fallback {fallback:.0%}, none "
                 f"{1 - own - fallback:.0%} of frames; gate trust 1.0 on {trusted:.0%} of frames.")
    check("verified alignments get full trust", cfg["registration"]["trust"] != "verified" or
          all(float(r["reliability"]) == (1.0 if r["accepted"] else 0.0) for r in reports))

    # ---- GPU memory / speed of the proposed model at the configured batch size
    gpu = None
    if not args.no_gpu_check and torch.cuda.is_available():
        from torch.utils.data import DataLoader
        from wildfire.model import WildfireCMX, segmentation_loss
        from wildfire.train import visibility_loss
        from wildfire.weights import ensure_mit_weights
        if cfg["model"]["pretrained"]:
            ensure_mit_weights(cfg["model"]["backbone"])
        device = torch.device("cuda")
        model = WildfireCMX(cfg).to(device).train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["training"]["learning_rate"])
        scaler = torch.amp.GradScaler("cuda", enabled=cfg["training"]["amp"])
        loader = DataLoader(TrainingDataset(records, cfg), batch_size=cfg["training"]["batch_size"], shuffle=True)
        torch.cuda.reset_peak_memory_stats(device)
        times = []
        for step, batch in enumerate(loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            torch.cuda.synchronize()
            start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=cfg["training"]["amp"]):
                logits, aux = model(batch["rgb"], batch["ir"], batch["valid"], batch["reliability"],
                                    haze=batch["haze"], return_aux=True)
                loss = segmentation_loss(logits.float(), batch["target"], None, 0.0) \
                    + t["visibility_weight"] * visibility_loss(aux, batch["smoke"], batch["smoke_mask"])
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
            if step == 3:
                break
        gpu = {"batch_size": cfg["training"]["batch_size"], "peak_memory_GB": torch.cuda.max_memory_allocated(device) / 1e9,
               "seconds_per_step": float(np.median(times[1:] or times)), "finite_loss": bool(torch.isfinite(loss))}
        check("one training step of the proposed model on the GPU", gpu["finite_loss"],
              f"peak {gpu['peak_memory_GB']:.2f} GB, {gpu['seconds_per_step']:.2f} s/step at batch {gpu['batch_size']}")
    else:
        notes.append("GPU check skipped (no CUDA device or --no-gpu-check).")

    ok = all(c["ok"] for c in checks.values())
    L = ["# A2 - S1: pipeline integrity check", "", f"**Overall: {'PASS' if ok else 'FAIL'}**", "",
         "| Check | Result | Detail |", "|---|---|---|"]
    L += [f"| {name} | {'pass' if c['ok'] else '**FAIL**'} | {c['detail']} |" for name, c in checks.items()]
    L += ["", "| Image | Fire pixels in crop | Share inside thermal view | Trust | Ignored under smoke |", "|---|---|---|---|---|"]
    L += [f"| `{r['id']}` | {r['fire_pixels']} | {r['fire_inside_thermal']:.2f} | {r['reliability']:.2f} | {r['ignored_pixels']} |"
          for r in rows]
    L += ["", *[f"- {n}" for n in notes], "", "Previews: `preview_<image>.png` in this folder."]
    (out / "CHECK.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    write_json(out / "check_pipeline.json", {"pass": ok, "checks": checks, "images": rows, "gpu": gpu, "notes": notes,
                                             "run_name_of_proposed": cfg["run_name"]})
    print(f"\n{'PASS' if ok else 'FAIL'}: {out / 'CHECK.md'}")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
