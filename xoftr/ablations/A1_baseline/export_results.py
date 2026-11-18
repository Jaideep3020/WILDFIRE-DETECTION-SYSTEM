"""Copy the A1 baseline results (values only) into ablations/A1_baseline/results/ so they can be committed.

  python ablations/A1_baseline/export_results.py              # after ablations/A1_baseline/run.py has finished
  python ablations/A1_baseline/export_results.py --partial    # export whatever exists so far

Writes ablations/A1_baseline/results/:
  RESULTS.md                      headline table, per-class scores, training curve, matching, data and settings
  comparison_table.md / .csv      the study table
  matching_summary.json           XoFTR matching-pair quality
  data_summary.json               images per split, image sizes, class shares
  <role>/config.json              the exact settings of each run (local paths removed)
  <role>/history.csv              per-epoch training loss and validation scores
  <role>/<val_calibration|test>/  metrics.json, confusion_matrix.csv, per_image.csv, active_pr.json, smoldering_pr.json
No images, checkpoints, matches or predictions are copied.
"""
import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from wildfire import CLASSES
from wildfire.common import read_json, write_json
from wildfire.studies import COLUMNS, fmt, signed, summary

EVAL_FILES = ("metrics.json", "confusion_matrix.csv", "per_image.csv", "active_pr.json", "smoldering_pr.json")


def strip_paths(cfg):
    """Settings without machine-specific paths."""
    cfg = json.loads(json.dumps(cfg))
    for key in ("data_root", "cache_root", "output_root", "drive_data_root"):
        cfg.pop(key, None)
    for section, key in (("registration", "checkpoint"), ("model", "pretrained_file")):
        if key in cfg.get(section, {}):
            cfg[section][key] = Path(cfg[section][key]).name
    return cfg


def data_summary(root, split):
    manifest = root / "manifests" / f"manifest_{split}.json"
    if not manifest.exists():
        return None
    records = read_json(manifest)
    out = {"site_used_for_choices": split, "images": dict(Counter(r["split"] for r in records)),
           "sites_per_split": {s: sorted({r["unit"] for r in records if r["split"] == s}) for s in ("train", "val", "test")},
           "clips_per_split": {s: len({r["clip"] for r in records if r["split"] == s}) for s in ("train", "val", "test")},
           "rgb_size_wxh": sorted({f"{r['width']}x{r['height']}" for r in records}),
           "thermal_size_wxh": sorted({f"{r['ir_width']}x{r['ir_height']}" for r in records}),
           "class_share_percent": {}}
    for s in ("train", "val", "test"):
        counts = [0] * 5
        for r in records:
            if r["split"] == s:
                counts = [a + b for a, b in zip(counts, r["class_counts"])]
        total = sum(counts) or 1
        out["class_share_percent"][s] = {name: round(100 * c / total, 3) for name, c in zip(CLASSES, counts)}
    return out


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, capture_output=True, text=True).stdout.strip()
    except Exception:
        return "unknown"


def _metrics(folder, label):
    path = folder / "evaluation" / label / "metrics.json"
    return read_json(path) if path.exists() else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="local_config.json")
    parser.add_argument("--out", default=str(HERE / "results"))
    parser.add_argument("--partial", action="store_true", help="export even if A1 has not finished")
    args = parser.parse_args()
    cfg = read_json(args.config)
    root = Path(cfg["output_root"])
    state_path = root / "studies" / "studies_state.json"
    state = read_json(state_path) if state_path.exists() else {}
    a1 = state.get("studies", {}).get("A1")
    if (a1 is None or not a1.get("done")) and not args.partial:
        raise SystemExit("A1 has not finished yet (no finished entry in studies/studies_state.json). "
                         "Let ablations/A1_baseline/run.py finish, or pass --partial.")
    split = state.get("split", "graminoid")
    study_dir = root / "studies" / "A1_baseline"
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    for name in ("comparison_table.md", "comparison_table.csv", "matching_summary.json"):
        if (study_dir / name).exists():
            shutil.copy2(study_dir / name, out / name)
    data = data_summary(root, split)
    if data:
        write_json(out / "data_summary.json", data)

    runs = (a1 or {}).get("runs") or [{"role": p.name, "run_name": p.name, "label": p.name}
                                      for p in sorted(root.glob("S_*")) if (p / "config.json").exists()]
    exported = []
    for r in runs:
        folder = root / r["run_name"]
        if not (folder / "config.json").exists():
            continue
        dest = out / r["role"]
        dest.mkdir()
        write_json(dest / "config.json", strip_paths(read_json(folder / "config.json")))
        for name in ("history.csv", "train_done.json"):
            if (folder / name).exists():
                shutil.copy2(folder / name, dest / name)
        for label in ("val_calibration", "test"):
            source = folder / "evaluation" / label
            if source.exists():
                (dest / label).mkdir()
                for name in EVAL_FILES:
                    if (source / name).exists():
                        shutil.copy2(source / name, dest / label / name)
        exported.append((r, folder))

    write_report(out, a1, exported, data, split)
    write_json(out / "_export_info.json", {"exported": time.strftime("%Y-%m-%d %H:%M:%S"), "code_version": git_commit(),
                                           "finished": bool(a1 and a1.get("done")),
                                           "runs": [r["run_name"] for r, _ in exported]})
    print(f"Exported {len(exported)} run(s) to {out}")


def write_report(out, a1, exported, data, split):
    lines = ["# A1 baseline: results", ""]
    if not (a1 and a1.get("done")):
        lines += ["> **Partial export:** the study had not finished when this was exported.", ""]
    lines += ["Values only. Single runs, one seed. Choices use validation scores; test scores are reported only "
              "(test is the held-out site).", ""]

    head = ["Run", *[c[2] for c in COLUMNS]]
    lines += ["## Headline numbers", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    base_recall = None
    for r, folder in exported:
        val, test = summary(_metrics(folder, "val_calibration")), summary(_metrics(folder, "test"))
        values = [({"val": val, "test": test}[part] or {}).get(key) for part, key, _ in COLUMNS]
        lines.append("| " + " | ".join([r.get("label", r["role"]), *[fmt(v) for v in values]]) + " |")
        if r["role"] == "baseline" and val:
            base_recall = val["active_recall"]
    for r, folder in exported:
        val = summary(_metrics(folder, "val_calibration"))
        if base_recall is not None and r["role"] != "baseline" and val:
            lines += ["", f"Δ validation Active recall of '{r.get('label', r['role'])}' vs the RGB baseline: "
                      f"{signed(val['active_recall'] - base_recall)}."]

    for label, title in (("val_calibration", "validation"), ("test", "test")):
        lines += ["", f"## Per-class scores: {title}", ""]
        for r, folder in exported:
            m = _metrics(folder, label)
            if not m:
                lines += [f"**{r.get('label', r['role'])}:** not evaluated yet.", ""]
                continue
            full = m["full_rgb"]
            lines += [f"**{r.get('label', r['role'])}** ({m['frames']} images; mIoU {fmt(full['mIoU'])}, macro Dice "
                      f"{fmt(full['macro_Dice'])}, pixel accuracy {fmt(full['pixel_accuracy'])}, "
                      f"{m['segmentation_seconds_per_frame']:.3f} s per image)", "",
                      "| Class | Recall | Precision | F1 / Dice | IoU | Pixels |", "|---|---|---|---|---|---|"]
            for name in CLASSES:
                c = full["per_class"][name]
                lines.append(f"| {name} | {fmt(c['recall'])} | {fmt(c['precision'])} | {fmt(c['F1'])} | {fmt(c['IoU'])} "
                             f"| {c['support_pixels']:,} |")
            lines += ["", "| Frame-level detection | Images with the class | Found | Missed | False alarms | Recall | Precision |",
                      "|---|---|---|---|---|---|---|"]
            for name, f in m["frame_detection"].items():
                lines.append(f"| {name} | {f['TP'] + f['FN']} | {f['TP']} | {f['FN']} | {f['FP']} | {fmt(f['recall'])} "
                             f"| {fmt(f['precision'])} |")
            lines.append("")

    for r, folder in exported:
        history = folder / "history.csv"
        if not history.exists():
            continue
        rows = list(csv.DictReader(history.open(encoding="utf-8")))
        best = max(rows, key=lambda x: float(x["val_mIoU"]))
        lines += [f"## Training curve: {r.get('label', r['role'])}", "",
                  f"Checkpoint kept: epoch {best['epoch']} (best validation mIoU). Validation in this table is on the "
                  "working grid; the tables above score the original label grid.", "",
                  "| Epoch | Train loss | Val mIoU | Val Active recall | Val Active precision | Val Active IoU | Val Smoldering recall | LR |",
                  "|---|---|---|---|---|---|---|---|"]
        for x in rows:
            def g(k):
                return fmt(float(x[k])) if x.get(k) not in (None, "") else "n/a"
            lines.append(f"| {x['epoch']} | {g('train_loss')} | {g('val_mIoU')} | {g('val_active_recall')} "
                         f"| {g('val_active_precision')} | {g('val_active_IoU')} | {g('val_smoldering_recall')} "
                         f"| {float(x['lr']):.2e} |")
        lines.append("")

    matching = (a1 or {}).get("matching")
    if matching is None and (out / "matching_summary.json").exists():
        matching = read_json(out / "matching_summary.json")
    if matching:
        lines += ["## XoFTR matching pairs (pretrained weights)", "", "| Measure | Value |", "|---|---|"]
        lines += [f"| {k.replace('_', ' ')} | {round(v, 2) if isinstance(v, float) else v} |" for k, v in matching.items()]
        lines.append("")

    if data:
        lines += ["## Data", "", "| Split | Images | Clips | Site | Active % | Smoldering % | Warm % | Background % | Unknown % |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for s in ("train", "val", "test"):
            share = data["class_share_percent"][s]
            lines.append(f"| {s} | {data['images'].get(s, 0)} | {data['clips_per_split'][s]} | "
                         f"{', '.join(data['sites_per_split'][s])} | " + " | ".join(f"{share[n]:.2f}" for n in CLASSES) + " |")
        lines += ["", f"RGB images {', '.join(data['rgb_size_wxh'])} px; thermal images {', '.join(data['thermal_size_wxh'])} px.", ""]
    if exported:
        c = read_json(exported[0][1] / "config.json")
        t, d = c["training"], c["data"]
        loss = "cross-entropy" + (" (class-weighted)" if t.get("class_weights", True) else " (unweighted)")
        if t["dice_weight"]:
            loss += f" + {t['dice_weight']} x Dice"
        rows = [("Encoder / decoder", f"{c['model']['backbone']} / SegFormer MLP decoder ({c['model']['decoder_dim']} channels)"),
                ("ImageNet-pretrained encoder", c["model"]["pretrained"]),
                ("Working grid (long side)", f"{d['working_long_side']} px"), ("Training crop", f"{d['crop_size']} px"),
                ("Crops per training image per epoch", d["patches_per_image"]),
                ("Inference tile / stride", f"{d['crop_size']} / {d['stride']} px"),
                ("Fire-centred crop probability", d["fire_crop_probability"]), ("Random flips", d.get("flip", True)),
                ("Thermal representation", d["thermal_repr"]), ("Alignment", c["registration"]["method"]),
                ("Epochs (max) / early-stopping patience", f"{t['epochs']} / {t['early_stopping_patience']}"),
                ("Batch size", t["batch_size"]),
                ("Optimiser", f"AdamW, learning rate {t['learning_rate']}, weight decay {t['weight_decay']}"),
                ("Schedule", "cosine annealing over the epochs"), ("Gradient clip", t["gradient_clip"]),
                ("Mixed precision", t["amp"]), ("Loss", loss),
                ("Thermal dropout / RGB corruption", f"{t['thermal_dropout']} / {t['rgb_corruption_probability']}"),
                ("Seed", c["seed"]), ("Site used for choices", split)]
        lines += ["## Settings used (from the runs' config.json)", "", "| Setting | Value |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in rows]
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
