"""Step-by-step ablation study, final evaluation and robustness tests.

Every experiment is resumable: completed stages are skipped, interrupted training
continues from the last finished epoch, and a failing experiment is logged and
skipped rather than stopping the study. After a Colab disconnect, simply rerun.

Outputs under <output_root>/ (Google Drive):
  registration_summary.csv    XoFTR pretrained / fine-tuned / pooled / CLAHE alignment quality
  matching_pairs/             XoFTR matches for every image pair (NPZ, CSV, preview JPG)
  preprocessed/               aligned thermal, valid mask, CLAHE version and overlay for every image pair
  xoftr_finetune_<split>/     fine-tuned XoFTR checkpoint and its history.csv
  ablation_summary.csv        one row per finished experiment, with differences from the baseline
  ablation_decisions.json     which variant won each step, and the final configuration
  ablation_errors.csv         experiments that failed or were skipped, with the reason
  robustness_summary.csv      corruption / missing-thermal tests of the final models
  FINAL_RESULTS.md            readable summary
  <run_name>/                 per-run history.csv, checkpoints, metrics, predictions
"""
from __future__ import annotations

import argparse
import copy
import csv
import gc
import time
import traceback
from pathlib import Path

from wildfire import CLASSES
from wildfire.common import (XOFTR_METHODS, digest, load_config, normalize_config, read_json,
                             retry_io, run_dir, write_json)

# Each step tests variants of ONE factor. The variant with the best VALIDATION mIoU is
# carried into the next step; test scores never influence a choice.
FUSION_MODELS = ("rgb", "thermal", "early", "cmx", "cmx_gated")
BASELINE = {"model.name": "rgb", "model.backbone": "mit_b0"}   # every run is compared with this
STEPS = {
    # "A" (every fusion model x every encoder) is built in main() from --fusion / --backbones.
    "B": ("registration", [
        {"registration.method": "xoftr"},                                        # per-pair XoFTR, no fallback
        {"registration.method": "xoftr_fallback"},                               # per-pair, else supplied
        {"registration.method": "xoftr_pooled"},                                 # one fit per frame range
        {"registration.method": "xoftr_fallback", "registration.weights": "finetuned"},
        {"registration.method": "xoftr_pooled", "registration.weights": "finetuned"},
        {"registration.method": "xoftr_fallback", "registration.clahe": True},   # CLAHE before matching
    ]),
    "C": ("thermal_preprocessing", [{"data.thermal_repr": "gray_clahe"}]),
    "D": ("training_regularization", [{"training.thermal_dropout": 0.0},
                                      {"training.rgb_corruption_probability": 0.0}]),
}
REGISTRATION_VARIANTS = [
    {"registration.method": "xoftr"},
    {"registration.method": "xoftr_pooled"},
    {"registration.method": "xoftr", "registration.clahe": True},
    {"registration.method": "xoftr", "registration.weights": "finetuned"},
    {"registration.method": "xoftr_pooled", "registration.weights": "finetuned"},
]


def fusion_step(fusion, backbones, batch_size):
    variants = []
    for backbone in backbones:
        for model in fusion:
            variant = {"model.name": model, "model.backbone": backbone}
            if backbone != "mit_b0":
                variant["training.batch_size"] = max(1, batch_size // 2)   # larger encoder, less memory
            variants.append(variant)
    return ("fusion_x_encoder", variants)
THERMAL_STEPS = {"B", "C"}  # meaningless for an RGB-only model
ROBUSTNESS = [("fog", 0.2), ("fog", 0.4), ("fog", 0.6), ("smoke", 0.3), ("smoke", 0.6), ("smoke", 0.9),
              ("dark", 0.3), ("dark", 0.6), ("blur", 0.4), ("blur", 0.8), ("thermal_off", 1.0)]
NAME_KEYS = ("model.name", "registration.method", "model.backbone", "data.thermal_repr", "training.batch_size")


def get(cfg, dotted):
    for part in dotted.split("."):
        cfg = cfg[part]
    return cfg


def apply(cfg, overrides):
    cfg = copy.deepcopy(cfg)
    for dotted, value in overrides.items():
        *parents, leaf = dotted.split(".")
        node = cfg
        for part in parents:
            node = node[part]
        node[leaf] = value
    return cfg


def configure(base, overrides, split):
    cfg = apply(base, overrides)
    cfg["split"] = split
    extra = {k: v for k, v in sorted(overrides.items()) if k not in NAME_KEYS}
    name = "_".join([split, cfg["model"]["name"], cfg["registration"]["method"],
                     cfg["model"]["backbone"].replace("mit_", ""), cfg["data"]["thermal_repr"]])
    if extra:
        name += "_" + "_".join(f"{k.split('.')[-1]}{v}" for k, v in extra.items()).replace(".", "p")
    cfg["run_name"] = name
    return normalize_config(cfg)


def log_error(root, name, stage, reason):
    path = Path(root) / "ablation_errors.csv"
    def action():
        path.parent.mkdir(parents=True, exist_ok=True)
        new = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if new:
                writer.writerow(["time", "run_name", "stage", "reason"])
            writer.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), name, stage, reason])
    retry_io(action)


def free_memory():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def prepare(cfg):
    from wildfire.dataset import build_manifest, download_dataset, load_manifest
    from wildfire.registration import prepare_cache
    download_dataset(cfg)
    manifest = Path(cfg["cache_root"]) / f"manifest_{cfg['split']}.json"
    records = load_manifest(cfg) if manifest.exists() else build_manifest(cfg)
    return prepare_cache(cfg, records)


def registration_study(base, split):
    """Matching pairs for EVERY image, XoFTR fine-tuning, and a registration quality table."""
    from wildfire.common import PROJECT
    from wildfire.registration import registration_summary
    from wildfire.xoftr_finetune import finetune
    root = Path(base["output_root"])
    if not (PROJECT / "weights" / "weights_xoftr_640.ckpt").is_file():
        print("[skip] registration study: weights/weights_xoftr_640.ckpt not found")
        log_error(root, f"registration_study_{split}", "setup", "skipped: XoFTR checkpoint missing")
        return
    rows = []
    try:
        cfg = configure(base, {"registration.method": "xoftr"}, split)
        records = prepare(cfg)          # runs pretrained XoFTR on all pairs and exports the matches
        try:
            finetune(cfg, records)
        except Exception as error:
            traceback.print_exc()
            log_error(root, f"xoftr_finetune_{split}", "finetune", f"{type(error).__name__}: {error}")
        free_memory()
        for variant in REGISTRATION_VARIANTS:
            cfg = configure(base, variant, split)
            if not Path(cfg["registration"]["checkpoint"]).is_file():
                continue
            try:
                summary = registration_summary(prepare(cfg))
                rows.append({"split": split, "method": cfg["registration"]["method"],
                             "weights": cfg["registration"]["weights"], "clahe": cfg["registration"]["clahe"], **summary})
            except Exception as error:
                traceback.print_exc()
                log_error(root, f"registration_{split}_{variant}", "prepare", f"{type(error).__name__}: {error}")
            free_memory()
    except Exception as error:
        traceback.print_exc()
        log_error(root, f"registration_study_{split}", "prepare", f"{type(error).__name__}: {error}")
    if rows:
        write_json(root / f"registration_summary_{split}.json", rows)
        merged = [r for p in sorted(root.glob("registration_summary_*.json")) for r in read_json(p)]
        write_csv(root / "registration_summary.csv", merged)


def val_score(cfg):
    history = run_dir(cfg) / "history.json"
    if not history.exists():
        return None
    scores = [r["val_mIoU"] for r in read_json(history)]
    return max(scores) if scores else None


def run_experiment(cfg, save_predictions=False):
    """Train + calibrate + evaluate one configuration. Returns best validation mIoU or None."""
    from wildfire.weights import ensure_mit_weights
    name, output = cfg["run_name"], run_dir(cfg)
    metrics_file = output / "evaluation" / "test" / "metrics.json"
    predictions = output / "evaluation" / "test" / "predictions"
    if metrics_file.exists() and (not save_predictions or predictions.exists()):
        print(f"[skip] {name}: already finished")
        return val_score(cfg)
    stage = "setup"
    try:
        print(f"\n{'=' * 78}\n[run] {name}\n{'=' * 78}")
        if cfg["registration"]["method"] in XOFTR_METHODS and not Path(cfg["registration"]["checkpoint"]).is_file():
            print(f"[skip] {name}: XoFTR checkpoint not found at {cfg['registration']['checkpoint']}")
            log_error(cfg["output_root"], name, stage, "skipped: XoFTR checkpoint missing")
            return None
        if cfg["model"]["pretrained"]:
            ensure_mit_weights(cfg["model"]["backbone"])
        stage = "prepare"
        records = prepare(cfg)
        stage = "train"
        if not (output / "train_done.json").exists():
            from wildfire.train import train
            train(cfg, records, resume=(output / "last.pt").exists())
            free_memory()
        stage = "calibrate"
        from wildfire.evaluate import calibrate, evaluate
        try:
            calibrate(cfg, records)
        except ValueError as error:  # e.g. no Active pixels in validation: keep default thresholds
            print(f"[warn] {name}: calibration unavailable ({error}); using configured thresholds")
            (output / "alarm_thresholds.json").unlink(missing_ok=True)
        stage = "evaluate"
        evaluate(cfg, records, save_outputs=save_predictions)
        return val_score(cfg)
    except Exception as error:
        traceback.print_exc()
        log_error(cfg["output_root"], name, stage, f"{type(error).__name__}: {error}")
        print(f"[error] {name} failed during {stage}; continuing with the next experiment")
        return None
    finally:
        free_memory()
        try:
            collect_summary(cfg["output_root"])
        except Exception:
            traceback.print_exc()


def collect_summary(root):
    """Rebuild ablation_summary.csv from every finished run found on Drive."""
    root, rows = Path(root), []
    for metrics_file in sorted(root.glob("*/evaluation/test/metrics.json")):
        folder = metrics_file.parents[2]
        try:
            cfg, m = read_json(folder / "config.json"), read_json(metrics_file)
            history = read_json(folder / "history.json") if (folder / "history.json").exists() else []
        except Exception:
            continue
        full, foot = m["full_rgb"], m["supplied_reference_footprint"]
        row = {"run_name": folder.name, "split": cfg["split"], "model": cfg["model"]["name"],
               "registration": cfg["registration"]["method"], "backbone": cfg["model"]["backbone"],
               "xoftr_weights": cfg["registration"].get("weights", "pretrained"),
               "matching_clahe": cfg["registration"]["clahe"],
               "thermal_repr": cfg["data"].get("thermal_repr", "color"),
               "thermal_dropout": cfg["training"]["thermal_dropout"],
               "rgb_corruption_p": cfg["training"]["rgb_corruption_probability"],
               "epochs_run": len(history),
               "best_val_mIoU": max((r["val_mIoU"] for r in history), default=None),
               "test_mIoU": full["mIoU"], "test_macro_F1": full["macro_F1"],
               "test_pixel_accuracy": full["pixel_accuracy"],
               "footprint_mIoU": foot["mIoU"]}
        for name in CLASSES:
            row[f"test_IoU_{name}"] = full["per_class"][name]["IoU"]
        for name in CLASSES[:2]:
            row[f"footprint_IoU_{name}"] = foot["per_class"][name]["IoU"]
            row[f"frame_F1_{name}"] = m["frame_detection"][name]["F1"]
        row["registration_unavailable_frames"] = m["registration_unavailable_frames"]
        row["seconds_per_frame"] = m["segmentation_seconds_per_frame"]
        rows.append(row)
    # Differences from the baseline (RGB-only, MiT-B0, default training) of the same split.
    for row in rows:
        reference = next((r for r in rows if r["split"] == row["split"] and r["model"] == BASELINE["model.name"]
                          and r["backbone"] == BASELINE["model.backbone"] and r["thermal_dropout"] > 0
                          and r["rgb_corruption_p"] > 0), None)
        row["is_baseline"] = reference is row
        for key in ("best_val_mIoU", "test_mIoU", "test_macro_F1", "test_IoU_active", "test_IoU_smoldering"):
            ok = reference is not None and row[key] is not None and reference[key] is not None
            row[f"delta_{key}_vs_baseline"] = row[key] - reference[key] if ok else None
    if rows:
        write_csv(root / "ablation_summary.csv", rows)
    return rows


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    def action():
        tmp = Path(str(path) + ".tmp")
        with tmp.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(path)
    retry_io(action)


def robustness(cfg):
    """Corruption and missing-thermal tests with fixed alignment; test labels stay clean."""
    from wildfire.evaluate import evaluate
    output = run_dir(cfg)
    if not (output / "best.pt").exists():
        return
    records = None
    for kind, severity in ROBUSTNESS:
        target = output / "evaluation" / f"test_{kind}_{severity:g}_fixed_alignment" / "metrics.json"
        if target.exists():
            continue
        try:
            if records is None:
                records = prepare(cfg)
            evaluate(cfg, records, corruption=kind, severity=severity,
                     output_suffix="_fixed_alignment", save_outputs=False)
        except Exception as error:
            traceback.print_exc()
            log_error(cfg["output_root"], cfg["run_name"], f"robustness_{kind}_{severity:g}", f"{type(error).__name__}: {error}")
        finally:
            free_memory()
        collect_robustness(cfg["output_root"])
    collect_robustness(cfg["output_root"])


def collect_robustness(root):
    root, rows = Path(root), []
    for metrics_file in sorted(root.glob("*/evaluation/test*/metrics.json")):
        label = metrics_file.parent.name
        if label != "test" and not label.endswith("_fixed_alignment"):
            continue
        folder = metrics_file.parents[2]
        if not any(folder.glob("evaluation/test_*_fixed_alignment/metrics.json")):
            continue  # only runs that had robustness tests
        try:
            m = read_json(metrics_file)
        except Exception:
            continue
        full, foot = m["full_rgb"], m["supplied_reference_footprint"]
        rows.append({"run_name": folder.name, "corruption": m["corruption"], "severity": m["severity"],
                     "test_mIoU": full["mIoU"], "test_macro_F1": full["macro_F1"],
                     "test_IoU_active": full["per_class"]["active"]["IoU"],
                     "test_IoU_smoldering": full["per_class"]["smoldering"]["IoU"],
                     "footprint_mIoU": foot["mIoU"],
                     "footprint_IoU_active": foot["per_class"]["active"]["IoU"],
                     "frame_F1_active": m["frame_detection"]["active"]["F1"]})
    if rows:
        write_csv(root / "robustness_summary.csv", rows)
    return rows


def write_report(root, decisions):
    lines = ["# HotSight ablation results", "",
             "Selection uses validation mIoU only. Test scores are reported, never used for choices.", ""]
    for step in decisions.get("steps", []):
        lines += [f"## Step {step['step']}: {step['factor']}", "", "| run | val mIoU | chosen |", "|---|---|---|"]
        for c in step["candidates"]:
            score = "failed/skipped" if c["val_mIoU"] is None else f"{c['val_mIoU']:.4f}"
            lines.append(f"| {c['run_name']} | {score} | {'yes' if c['run_name'] == step['winner'] else ''} |")
        lines.append("")
    summary = {r["run_name"]: r for r in collect_summary(root)}
    lines += ["## Final configuration", "", f"`{decisions.get('final_overrides')}`", "",
              "| run | val mIoU | test mIoU | test macro-F1 | Active IoU | Smoldering IoU | test mIoU vs baseline |",
              "|---|---|---|---|---|---|---|"]
    def fmt(v):
        return "n/a" if v in (None, "") else f"{float(v):.4f}"
    for name in list(dict.fromkeys(decisions.get("baseline_runs", []) + decisions.get("final_runs", []))):
        r = summary.get(name)
        if r:
            lines.append(f"| {name} | {fmt(r['best_val_mIoU'])} | {fmt(r['test_mIoU'])} | {fmt(r['test_macro_F1'])} "
                         f"| {fmt(r['test_IoU_active'])} | {fmt(r['test_IoU_smoldering'])} "
                         f"| {fmt(r['delta_test_mIoU_vs_baseline'])} |")
    lines += ["", "Full tables: `ablation_summary.csv`, `robustness_summary.csv`. "
              "Segmentation masks and overlays: `<run>/evaluation/test/predictions/`.", ""]
    text = "\n".join(lines)
    retry_io(lambda: (Path(root) / "FINAL_RESULTS.md").write_text(text, encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="local_config.json")
    parser.add_argument("--steps", default="A,B,C,D", help="comma-separated subset of A,B,C,D")
    parser.add_argument("--fusion", default=",".join(FUSION_MODELS), help="fusion models for step A")
    parser.add_argument("--backbones", default="mit_b0,mit_b2", help="encoders for step A")
    parser.add_argument("--no-registration-study", action="store_true")
    parser.add_argument("--save-all-predictions", action="store_true",
                        help="save masks/overlays for EVERY experiment, not only the final runs (large)")
    parser.add_argument("--quick", action="store_true", help="fewer registration variants, for a fast end-to-end check")
    parser.add_argument("--split", default="graminoid", help="held-out split used for the ablation")
    parser.add_argument("--final-splits", default="graminoid,canopy", help="splits for the final model")
    parser.add_argument("--no-robustness", action="store_true")
    args = parser.parse_args()
    base = load_config(args.config)
    root = Path(base["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    decisions_path = root / "ablation_decisions.json"
    decisions = {"ablation_split": args.split, "steps": [], "baseline": BASELINE}
    final_splits = [s.strip() for s in args.final_splits.split(",") if s.strip()]
    steps = dict(STEPS)
    if args.quick:
        steps["B"] = ("registration", [{"registration.method": "xoftr_fallback", "registration.weights": "finetuned"}])
        REGISTRATION_VARIANTS[:] = [{"registration.method": "xoftr", "registration.weights": "finetuned"}]
    steps["A"] = fusion_step([m.strip() for m in args.fusion.split(",") if m.strip()],
                             [b.strip() for b in args.backbones.split(",") if b.strip()],
                             base["training"]["batch_size"])
    studied = set()

    def study(split):
        if not args.no_registration_study and split not in studied:
            studied.add(split)
            registration_study(base, split)

    study(args.split)

    best = {"overrides": {}, "score": None, "name": None}          # best overall
    best_thermal = {"overrides": {}, "score": None, "name": None}  # best model that uses thermal
    done = {}

    def consider(overrides):
        cfg = configure(base, overrides, args.split)
        if cfg["run_name"] not in done:
            done[cfg["run_name"]] = run_experiment(cfg, save_predictions=args.save_all_predictions)
        score = done[cfg["run_name"]]
        if score is not None:
            entry = {"overrides": dict(overrides), "score": score, "name": cfg["run_name"]}
            if best["score"] is None or score > best["score"]:
                best.update(entry)
            if cfg["model"]["name"] != "rgb" and (best_thermal["score"] is None or score > best_thermal["score"]):
                best_thermal.update(entry)
        return {"run_name": cfg["run_name"], "val_mIoU": score, "overrides": dict(overrides)}

    consider(BASELINE)   # the baseline always runs first
    for key in [s.strip().upper() for s in args.steps.split(",") if s.strip()]:
        factor, variants = steps[key]
        start = best
        if key in THERMAL_STEPS and get(configure(base, best["overrides"], args.split), "model.name") == "rgb":
            if best_thermal["score"] is None:
                print(f"[skip] step {key} ({factor}): no working thermal model to vary")
                continue
            start = best_thermal  # vary the best fusion model; RGB-only stays the overall leader unless beaten
        origin = dict(start["overrides"])
        candidates = []
        if start["name"]:
            candidates.append({"run_name": start["name"], "val_mIoU": start["score"], "overrides": origin})
        for variant in variants:
            candidates.append(consider({**origin, **variant}))
        valid = [c for c in candidates if c["val_mIoU"] is not None]
        winner = max(valid, key=lambda c: c["val_mIoU"])["run_name"] if valid else None
        decisions["steps"].append({"step": key, "factor": factor, "candidates": candidates, "winner": winner,
                                   "overall_best_after_step": best["name"]})
        write_json(decisions_path, decisions)
        print(f"\n>>> Step {key} ({factor}) winner: {winner}; overall best so far: {best['name']} ({best['score']})")

    if best["score"] is None:
        print("No experiment finished successfully; see ablation_errors.csv")
        return
    decisions["final_overrides"] = best["overrides"]
    decisions["final_runs"] = []
    decisions["baseline_runs"] = []
    for split in final_splits:
        study(split)   # fine-tuned XoFTR and matching pairs for this split's training set
        reference = configure(base, BASELINE, split)
        run_experiment(reference, save_predictions=True)   # baseline masks/overlays for comparison
        cfg = configure(base, best["overrides"], split)
        run_experiment(cfg, save_predictions=True)   # saves masks, overlays and region files to Drive
        decisions["final_runs"].append(cfg["run_name"])
        decisions["baseline_runs"].append(reference["run_name"])
        write_json(decisions_path, decisions)
        if not args.no_robustness:
            robustness(cfg)
            if reference["run_name"] != cfg["run_name"]:
                robustness(reference)   # so robustness can be compared with the baseline
    collect_summary(root)
    collect_robustness(root)
    write_report(root, decisions)
    print(f"\nDone. Results are in {root}")


if __name__ == "__main__":
    main()
