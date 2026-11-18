"""Copy the A1 baseline results (values only) into ablations/A1_baseline/results/<split>/ so they can be committed.

  python ablations/A1_baseline/export_results.py --split both     # after ablations/A1_baseline/run.py has finished
  python ablations/A1_baseline/export_results.py --partial        # export whatever exists so far

Writes ablations/A1_baseline/results/<split>/ (one folder per held-out site):
  RESULTS.md                      headline table (mean ± spread over seeds), per-class scores, training curves,
                                  matching, data and settings
  comparison_table.md / .csv      the study table
  matching_summary.json           XoFTR matching-pair quality
  data_summary.json               images per split, image sizes, class shares
  <role>/seed<N>/config.json      the exact settings of each run (local paths removed)
  <role>/seed<N>/history.csv      per-epoch training loss and validation scores
  <role>/seed<N>/<val_calibration|test>/  metrics.json, confusion_matrix.csv, per_image.csv, active_pr.json, smoldering_pr.json
No images, checkpoints, matches or predictions are copied. Only results/<split>/ is replaced; anything else in
results/ (for example the first single-seed export) is left alone.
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
from wildfire.study import split_list
from wildfire.studies import COLUMNS, aggregate, fmt, fmt_sd, signed, summary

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
    out = {"held_out_site": split, "images": dict(Counter(r["split"] for r in records)),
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


def runs_of(a1, root, split):
    """[(role, label, [(seed, run folder), ...])] from the study record, or from the run folders when partial."""
    if a1 and a1.get("runs"):
        return [(r["role"], r.get("label", r["role"]),
                 [(one["seed"], root / one["run_name"]) for one in r.get("per_seed", [])]) for r in a1["runs"]]
    found = {}
    for p in sorted(root.glob(f"S_{split}_*")):
        if (p / "config.json").exists():
            c = read_json(p / "config.json")
            role = "baseline" if c["model"]["name"] == "rgb" else "multimodal"
            found.setdefault(role, []).append((c["seed"], p))
    return [(role, role, seeds) for role, seeds in found.items()]


def export_split(root, split, out, partial):
    state_path = root / "studies" / split / "studies_state.json"
    state = read_json(state_path) if state_path.exists() else {}
    a1 = state.get("studies", {}).get("A1")
    if (a1 is None or not a1.get("done")) and not partial:
        raise SystemExit(f"A1 has not finished yet for {split} (no finished entry in {state_path}). "
                         "Let ablations/A1_baseline/run.py finish, or pass --partial.")
    study_dir = root / "studies" / split / "A1_baseline"
    out = out / split
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    for name in ("comparison_table.md", "comparison_table.csv", "matching_summary.json"):
        if (study_dir / name).exists():
            shutil.copy2(study_dir / name, out / name)
    data = data_summary(root, split)
    if data:
        write_json(out / "data_summary.json", data)

    exported = []
    for role, label, seeds in runs_of(a1, root, split):
        kept = []
        for seed, folder in seeds:
            if not (folder / "config.json").exists():
                continue
            dest = out / role / f"seed{seed}"
            dest.mkdir(parents=True)
            write_json(dest / "config.json", strip_paths(read_json(folder / "config.json")))
            for name in ("history.csv", "train_done.json"):
                if (folder / name).exists():
                    shutil.copy2(folder / name, dest / name)
            for part in ("val_calibration", "test"):
                source = folder / "evaluation" / part
                if source.exists():
                    (dest / part).mkdir()
                    for name in EVAL_FILES:
                        if (source / name).exists():
                            shutil.copy2(source / name, dest / part / name)
            kept.append((seed, folder))
        if kept:
            exported.append((role, label, kept))

    write_report(out, a1, exported, data, split)
    write_json(out / "_export_info.json", {"exported": time.strftime("%Y-%m-%d %H:%M:%S"), "code_version": git_commit(),
                                           "held_out_site": split, "finished": bool(a1 and a1.get("done")),
                                           "runs": [f.name for _, _, kept in exported for _, f in kept]})
    print(f"Exported {sum(len(k) for _, _, k in exported)} run(s) for {split} to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="local_config.json")
    parser.add_argument("--split", default="graminoid", help="held-out site: graminoid, canopy or both")
    parser.add_argument("--out", default=str(HERE / "results"))
    parser.add_argument("--partial", action="store_true", help="export even if A1 has not finished")
    args = parser.parse_args()
    root = Path(read_json(args.config)["output_root"])
    for split in split_list(args.split):
        export_split(root, split, Path(args.out), args.partial)


def write_report(out, a1, exported, data, split):
    other = {"graminoid": "Canopy", "canopy": "Graminoid"}[split]
    lines = [f"# A1 baseline: results (held out: {split.capitalize()})", ""]
    if not (a1 and a1.get("done")):
        lines += ["> **Partial export:** the study had not finished when this was exported.", ""]
    n_seeds = max((len(kept) for _, _, kept in exported), default=0)
    lines += [f"Values only. Trained and validated on {other}, tested on {split.capitalize()} (never seen in training). "
              f"{n_seeds} seed(s) per setting; values are the mean over seeds ± the sample standard deviation. "
              "Checkpoints kept by validation Active recall with a minimum Active precision. Choices use validation "
              "scores; test scores are reported only.", ""]

    head = ["Run", "Seeds", *[c[2] for c in COLUMNS]]
    lines += ["## Headline numbers", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    means = {}
    for role, label, kept in exported:
        val, val_sd = aggregate([summary(_metrics(f, "val_calibration")) for _, f in kept])
        test, test_sd = aggregate([summary(_metrics(f, "test")) for _, f in kept])
        means[role] = (val, val_sd)
        cells = [fmt_sd(({"val": val, "test": test}[part] or {}).get(key),
                        ({"val": val_sd, "test": test_sd}[part] or {}).get(key)) for part, key, _ in COLUMNS]
        lines.append("| " + " | ".join([label, str(len(kept)), *cells]) + " |")
    base_val = (means.get("baseline") or (None, None))[0]
    for role, label, _ in exported:
        val = (means.get(role) or (None, None))[0]
        if base_val and val and role != "baseline":
            lines += ["", f"Δ validation Active recall of '{label}' vs the RGB baseline: "
                      f"{signed(val['active_recall'] - base_val['active_recall'])} (pixel), "
                      f"{signed((val['active_frame_recall'] or 0) - (base_val['active_frame_recall'] or 0))} (frame)."]

    for part, title in (("val_calibration", "validation"), ("test", "test")):
        lines += ["", f"## Per-class scores: {title}", ""]
        for role, label, kept in exported:
            for seed, folder in kept:
                m = _metrics(folder, part)
                name = f"{label}, seed {seed}"
                if not m:
                    lines += [f"**{name}:** not evaluated yet.", ""]
                    continue
                full = m["full_rgb"]
                lines += [f"**{name}** ({m['frames']} images; mIoU {fmt(full['mIoU'])}, macro Dice "
                          f"{fmt(full['macro_Dice'])}, pixel accuracy {fmt(full['pixel_accuracy'])}, "
                          f"{m['segmentation_seconds_per_frame']:.3f} s per image)", "",
                          "| Class | Recall | Precision | F1 / Dice | IoU | Pixels |", "|---|---|---|---|---|---|"]
                for cls in CLASSES:
                    c = full["per_class"][cls]
                    lines.append(f"| {cls} | {fmt(c['recall'])} | {fmt(c['precision'])} | {fmt(c['F1'])} | {fmt(c['IoU'])} "
                                 f"| {c['support_pixels']:,} |")
                lines += ["", "| Frame-level detection | Images with the class | Found | Missed | False alarms | Recall | Precision |",
                          "|---|---|---|---|---|---|---|"]
                for cls, f in m["frame_detection"].items():
                    lines.append(f"| {cls} | {f['TP'] + f['FN']} | {f['TP']} | {f['FN']} | {f['FP']} | {fmt(f['recall'])} "
                                 f"| {fmt(f['precision'])} |")
                lines.append("")

    for role, label, kept in exported:
        for seed, folder in kept:
            history = folder / "history.csv"
            if not history.exists():
                continue
            rows = list(csv.DictReader(history.open(encoding="utf-8")))
            done = read_json(folder / "train_done.json") if (folder / "train_done.json").exists() else {}
            kept_epoch, rule = done.get("best_epoch"), done.get("selected_by", "mIoU")
            if kept_epoch is None:   # runs from before the selection rule was recorded kept the best mIoU
                kept_epoch = max(rows, key=lambda x: float(x["val_mIoU"]))["epoch"]
            lines += [f"## Training curve: {label}, seed {seed}", "",
                      f"Checkpoint kept: epoch {kept_epoch} (best validation {rule.replace('_', ' ')}). Validation in "
                      "this table is on the working grid; the tables above score the original label grid.", "",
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
        c = read_json(exported[0][2][0][1] / "config.json")
        t, d = c["training"], c["data"]
        loss = "cross-entropy" + (" (class-weighted)" if t.get("class_weights", True) else " (unweighted)")
        if t["dice_weight"]:
            loss += f" + {t['dice_weight']} x Dice"
        rule = t.get("select_metric", "mIoU")
        if rule == "active_recall":
            rule = f"validation Active recall (Active precision at least {t.get('min_active_precision', 0.3)})"
        seeds = sorted({seed for _, _, kept in exported for seed, _ in kept})
        rows = [("Encoder / decoder", f"{c['model']['backbone']} / SegFormer MLP decoder ({c['model']['decoder_dim']} channels)"),
                ("ImageNet-pretrained encoder", c["model"]["pretrained"]),
                ("Working grid (long side)", f"{d['working_long_side']} px"), ("Training crop", f"{d['crop_size']} px"),
                ("Crops per training image per epoch", d["patches_per_image"]),
                ("Inference tile / stride", f"{d['crop_size']} / {d['stride']} px"),
                ("Fire-centred crop probability", d["fire_crop_probability"]), ("Random flips", d.get("flip", True)),
                ("Thermal representation", d["thermal_repr"]), ("Alignment", c["registration"]["method"]),
                ("Epochs (max) / early-stopping patience", f"{t['epochs']} / {t['early_stopping_patience']}"),
                ("Checkpoint kept by", rule),
                ("Batch size", t["batch_size"]),
                ("Optimiser", f"AdamW, learning rate {t['learning_rate']}, weight decay {t['weight_decay']}"),
                ("Schedule", "cosine annealing over the epochs"), ("Gradient clip", t["gradient_clip"]),
                ("Mixed precision", t["amp"]), ("Loss", loss),
                ("Thermal dropout / RGB corruption", f"{t['thermal_dropout']} / {t['rgb_corruption_probability']}"),
                ("Seeds", ", ".join(map(str, seeds))), ("Held-out (test) site", split)]
        lines += ["## Settings used (from the runs' config.json)", "", "| Setting | Value |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in rows]
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
