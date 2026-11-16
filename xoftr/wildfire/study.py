"""Shared building blocks for the step scripts in steps/.

Every ablation step varies ONE factor around the best setting found so far. The variant with the best
VALIDATION mIoU is carried forward (stored in <output_root>/ablation_state.json); test scores are
reported but never used to choose.
"""
from __future__ import annotations

import argparse
import copy
import csv
import gc
import time
import traceback
from pathlib import Path

from . import CLASSES
from .common import (PROJECT, XOFTR_METHODS, load_config, normalize_config, read_json, retry_io,
                     run_dir, write_json)

FUSION_MODELS = ("rgb", "thermal", "early", "cmx", "cmx_gated")
BASELINE = {"model.name": "rgb", "model.backbone": "mit_b0"}   # every run is compared with this
ROBUSTNESS = [("fog", 0.2), ("fog", 0.4), ("fog", 0.6), ("smoke", 0.3), ("smoke", 0.6), ("smoke", 0.9),
              ("dark", 0.3), ("dark", 0.6), ("blur", 0.4), ("blur", 0.8), ("thermal_off", 1.0)]
NAME_KEYS = ("model.name", "registration.method", "model.backbone", "data.thermal_repr", "training.batch_size")
THERMAL_STEPS = {"registration", "preprocessing"}   # meaningless for an RGB-only model

REGISTRATION_STUDY_VARIANTS = [
    {"registration.method": "xoftr"},
    {"registration.method": "xoftr_pooled"},
    {"registration.method": "xoftr", "registration.clahe": True},
    {"registration.method": "xoftr", "registration.weights": "finetuned"},
    {"registration.method": "xoftr_pooled", "registration.weights": "finetuned"},
]
REGISTRATION_ABLATION_VARIANTS = [
    {"registration.method": "xoftr"},                                        # per-pair XoFTR, no fallback
    {"registration.method": "xoftr_fallback"},                               # per-pair, else supplied
    {"registration.method": "xoftr_pooled"},                                 # one fit per frame range
    {"registration.method": "xoftr_fallback", "registration.weights": "finetuned"},
    {"registration.method": "xoftr_pooled", "registration.weights": "finetuned"},
    {"registration.method": "xoftr_fallback", "registration.clahe": True},   # CLAHE before matching
]
QUICK_REGISTRATION_VARIANT = {"registration.method": "xoftr_fallback", "registration.weights": "finetuned"}
PREPROCESSING_VARIANTS = [{"data.thermal_repr": "gray_clahe"}]
REGULARIZATION_VARIANTS = [{"training.thermal_dropout": 0.0}, {"training.rgb_corruption_probability": 0.0}]


# ----------------------------------------------------------------------------- config helpers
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


def fusion_variants(fusion, backbones, batch_size):
    variants = []
    for backbone in backbones:
        for model in fusion:
            variant = {"model.name": model, "model.backbone": backbone}
            if backbone != "mit_b0":
                variant["training.batch_size"] = max(1, batch_size // 2)   # larger encoder, less memory
            variants.append(variant)
    return variants


def split_list(text):
    splits = [s.strip() for s in text.split(",") if s.strip()]
    if splits == ["both"]:
        splits = ["graminoid", "canopy"]
    for s in splits:
        if s not in ("graminoid", "canopy"):
            raise SystemExit(f"split must be graminoid, canopy or both (got {s!r})")
    return splits


def common_parser(description, split_help="held-out split", default_split="graminoid"):
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="local_config.json", help="settings file written by steps/00_make_config.py")
    parser.add_argument("--split", default=default_split, help=split_help + " (graminoid, canopy or both)")
    return parser


def load_base(args):
    path = Path(args.config)
    if not path.is_file():
        raise SystemExit(f"{path} not found. Run: python steps/00_make_config.py")
    base = load_config(path)
    Path(base["output_root"]).mkdir(parents=True, exist_ok=True)
    return base


# ----------------------------------------------------------------------------- logging / memory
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


# ----------------------------------------------------------------------------- data / registration
def restore_audit(cfg):
    """Copy the audit saved with the results back into the local cache if the dataset is reachable."""
    from .dataset import resolve_paths
    saved = Path(cfg["output_root"]) / "manifests" / f"manifest_{cfg['split']}.json"
    if not saved.exists():
        return False
    records = read_json(saved)
    if not records or not Path(resolve_paths(records[:1], cfg["data_root"])[0]["rgb"]).is_file():
        return False   # dataset moved or not mounted: the audit must be redone
    write_json(Path(cfg["cache_root"]) / f"manifest_{cfg['split']}.json", records)
    audit = saved.with_name(f"audit_{cfg['split']}.json")
    if audit.exists():
        write_json(Path(cfg["cache_root"]) / f"audit_{cfg['split']}.json", read_json(audit))
    return True


def ensure_manifest(cfg):
    """The audited manifest lives on the Colab disk, so it is gone after a runtime reset."""
    manifest = Path(cfg["cache_root"]) / f"manifest_{cfg['split']}.json"
    saved = Path(cfg["output_root"]) / "manifests" / f"manifest_{cfg['split']}.json"
    if not manifest.exists() and restore_audit(cfg):
        print(f"Restored the saved audit from {saved} (no re-audit needed)")
    if not manifest.exists():
        raise SystemExit(f"[missing] {manifest}\nRun first:  python steps/01_data.py --split {cfg['split']}\n"
                         "(it audits the data once; with data read from Drive this is saved and restored automatically)")


def prepare(cfg):
    """Aligned + pre-processed cache for one registration variant (matches are computed if missing)."""
    from .dataset import load_manifest
    from .registration import prepare_cache
    ensure_manifest(cfg)
    return prepare_cache(cfg, load_manifest(cfg))


def xoftr_available():
    return (PROJECT / "weights" / "weights_xoftr_640.ckpt").is_file()


# ----------------------------------------------------------------------------- experiments
def val_score(cfg):
    history = run_dir(cfg) / "history.json"
    if not history.exists():
        return None
    scores = [r["val_mIoU"] for r in read_json(history)]
    return max(scores) if scores else None


def run_experiment(cfg, stage="all", save_predictions=False):
    """stage: 'train' (prepare + train), 'evaluate' (calibrate + test scoring) or 'all'.
    Returns the best validation mIoU, or None if the run has not trained or failed."""
    from .weights import ensure_mit_weights
    name, output = cfg["run_name"], run_dir(cfg)
    do_train, do_eval = stage in ("train", "all"), stage in ("evaluate", "all")
    metrics_file = output / "evaluation" / "test" / "metrics.json"
    predictions = output / "evaluation" / "test" / "predictions"
    current = "setup"
    try:
        if cfg["registration"]["method"] in XOFTR_METHODS and not Path(cfg["registration"]["checkpoint"]).is_file():
            hint = ("Run steps/03_finetune_xoftr.py first." if cfg["registration"].get("weights") == "finetuned"
                    else "Copy weights_xoftr_640.ckpt into weights/.")
            print(f"[skip] {name}: XoFTR checkpoint not found at {cfg['registration']['checkpoint']}. {hint}")
            log_error(cfg["output_root"], name, current, f"skipped: XoFTR checkpoint missing. {hint}")
            return None
        if do_train and not (output / "train_done.json").exists():
            print(f"\n{'=' * 78}\n[train] {name}\n{'=' * 78}")
            if cfg["model"]["pretrained"]:
                ensure_mit_weights(cfg["model"]["backbone"])
            current = "prepare"
            records = prepare(cfg)
            current = "train"
            from .train import train
            train(cfg, records, resume=(output / "last.pt").exists())
            free_memory()
        elif do_train:
            print(f"[skip] {name}: already trained")
        if do_eval:
            if not (output / "best.pt").exists():
                print(f"[skip] {name}: not trained yet (run the train stage first)")
                log_error(cfg["output_root"], name, "evaluate", "skipped: not trained yet")
                return None
            if metrics_file.exists() and (not save_predictions or predictions.exists()):
                print(f"[skip] {name}: already evaluated")
            else:
                print(f"\n{'=' * 78}\n[evaluate] {name}\n{'=' * 78}")
                current = "prepare"
                records = prepare(cfg)
                current = "calibrate"
                from .evaluate import calibrate, evaluate
                try:
                    calibrate(cfg, records)
                except ValueError as error:  # e.g. no Active pixels in validation: keep default thresholds
                    print(f"[warn] {name}: calibration unavailable ({error}); using configured thresholds")
                    (output / "alarm_thresholds.json").unlink(missing_ok=True)
                current = "evaluate"
                evaluate(cfg, records, save_outputs=save_predictions)
        return val_score(cfg)
    except Exception as error:
        traceback.print_exc()
        log_error(cfg["output_root"], name, current, f"{type(error).__name__}: {error}")
        print(f"[error] {name} failed during {current}; continuing with the next experiment")
        return None
    finally:
        free_memory()
        if do_eval:
            try:
                collect_summary(cfg["output_root"])
            except Exception:
                traceback.print_exc()


def robustness(cfg, tracker=None):
    """Corruption and missing-thermal tests with fixed alignment; test labels stay clean."""
    from .evaluate import evaluate
    output = run_dir(cfg)
    if not (output / "best.pt").exists():
        print(f"[skip] robustness {cfg['run_name']}: not trained")
        if tracker:
            tracker.item(cfg["run_name"], "skipped", "not trained")
        return
    records, failed = None, 0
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
            failed += 1
            traceback.print_exc()
            log_error(cfg["output_root"], cfg["run_name"], f"robustness_{kind}_{severity:g}", f"{type(error).__name__}: {error}")
        finally:
            free_memory()
        collect_robustness(cfg["output_root"])
    collect_robustness(cfg["output_root"])
    if tracker:
        tracker.item(cfg["run_name"], "failed" if failed else "done", f"{failed} test(s) failed" if failed else "all corruptions")


# ----------------------------------------------------------------------------- summaries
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


def write_report(root, state):
    lines = ["# HotSight ablation results", "",
             "Selection uses validation mIoU only. Test scores are reported, never used for choices.", ""]
    for key, step in state.data.get("steps", {}).items():
        lines += [f"## Step {key}", "", "| run | val mIoU | chosen |", "|---|---|---|"]
        for c in step.get("candidates", []):
            score = "failed/skipped" if c["val_mIoU"] is None else f"{c['val_mIoU']:.4f}"
            lines.append(f"| {c['run_name']} | {score} | {'yes' if c['run_name'] == step.get('winner') else ''} |")
        lines.append("")
    summary = {r["run_name"]: r for r in collect_summary(root)}
    final = state.data.get("final", {})
    lines += ["## Final configuration", "", f"`{final.get('overrides', state.data.get('best', {}).get('overrides'))}`", "",
              "| run | val mIoU | test mIoU | test macro-F1 | Active IoU | Smoldering IoU | test mIoU vs baseline |",
              "|---|---|---|---|---|---|---|"]
    def fmt(v):
        return "n/a" if v in (None, "") else f"{float(v):.4f}"
    for name in list(dict.fromkeys(final.get("baseline_runs", []) + final.get("final_runs", []))):
        r = summary.get(name)
        if r:
            lines.append(f"| {name} | {fmt(r['best_val_mIoU'])} | {fmt(r['test_mIoU'])} | {fmt(r['test_macro_F1'])} "
                         f"| {fmt(r['test_IoU_active'])} | {fmt(r['test_IoU_smoldering'])} "
                         f"| {fmt(r['delta_test_mIoU_vs_baseline'])} |")
    lines += ["", "Full tables: `registration_summary.csv`, `ablation_summary.csv`, `robustness_summary.csv`. "
              "Segmentation masks and overlays: `<run>/evaluation/test/predictions/`.", ""]
    text = "\n".join(lines)
    retry_io(lambda: (Path(root) / "FINAL_RESULTS.md").write_text(text, encoding="utf-8"))


# ----------------------------------------------------------------------------- ablation state
class State:
    """Carry-forward bookkeeping shared by the ablation scripts, saved on Drive."""

    def __init__(self, base, split):
        self.base, self.split = base, split
        self.path = Path(base["output_root"]) / "ablation_state.json"
        self.data = read_json(self.path) if self.path.exists() else {}
        if self.data and self.data.get("split") != split:
            raise SystemExit(f"ablation_state.json was created for split {self.data.get('split')!r}, not {split!r}. "
                             "Use the same --split for all ablation steps (default graminoid).")
        self.data.setdefault("split", split)
        self.data.setdefault("baseline", BASELINE)
        self.data.setdefault("best", {"overrides": {}, "score": None, "name": None})
        self.data.setdefault("best_thermal", {"overrides": {}, "score": None, "name": None})
        self.data.setdefault("steps", {})

    def save(self):
        write_json(self.path, self.data)

    def update_best(self, overrides, score, name, model):
        if score is None:
            return
        entry = {"overrides": dict(overrides), "score": score, "name": name}
        if self.data["best"]["score"] is None or score > self.data["best"]["score"]:
            self.data["best"] = entry
        if model != "rgb" and (self.data["best_thermal"]["score"] is None or score > self.data["best_thermal"]["score"]):
            self.data["best_thermal"] = entry

    def consider(self, overrides, stage="all", save_predictions=False):
        cfg = configure(self.base, overrides, self.split)
        score = run_experiment(cfg, stage=stage, save_predictions=save_predictions)
        self.update_best(overrides, score, cfg["run_name"], cfg["model"]["name"])
        return {"run_name": cfg["run_name"], "val_mIoU": score, "overrides": dict(overrides)}

    def require(self, previous, allow_skip):
        missing = [k for k in previous if self.data["steps"].get(k, {}).get("trained") is not True]
        if missing and not allow_skip:
            raise SystemExit(f"Earlier step(s) not finished: {', '.join(missing)}.\n"
                             "Run the steps in order (see README), or pass --allow-skip to continue from the "
                             "current best setting anyway.")

    def run_step(self, key, variants, stage="all", save_predictions=False, previous=(), allow_skip=False, tracker=None):
        """Vary one factor around the current best; record the winner by validation mIoU."""
        if stage in ("train", "all"):
            self.require(previous, allow_skip)
        step = self.data["steps"].setdefault(key, {})
        if "origin" not in step:   # fixed the first time, so reruns are deterministic
            start = self.data["best"]
            if key in THERMAL_STEPS and get(configure(self.base, start["overrides"], self.split), "model.name") == "rgb":
                if self.data["best_thermal"]["score"] is None:
                    print(f"[skip] step {key}: no working thermal model to vary yet")
                    if tracker:
                        tracker.item(key, "skipped", "no thermal model trained")
                    return
                start = self.data["best_thermal"]
            step["origin"] = {"overrides": dict(start["overrides"]), "name": start["name"], "score": start["score"]}
            self.save()
        origin = step["origin"]
        candidates = []
        if origin["name"]:
            candidates.append({"run_name": origin["name"], "val_mIoU": origin["score"], "overrides": origin["overrides"]})
        for variant in variants:
            overrides = {**origin["overrides"], **variant}
            candidate = self.consider(overrides, stage=stage, save_predictions=save_predictions)
            candidates.append(candidate)
            if tracker:
                tracker.item(candidate["run_name"], "done" if candidate["val_mIoU"] is not None else "failed",
                             f"val mIoU {candidate['val_mIoU']}")
        valid = [c for c in candidates if c["val_mIoU"] is not None]
        step["candidates"] = candidates
        step["winner"] = max(valid, key=lambda c: c["val_mIoU"])["run_name"] if valid else None
        if stage in ("train", "all") and valid:
            step["trained"] = True
        step["overall_best_after_step"] = self.data["best"]["name"]
        self.save()
        print(f"\n>>> Step {key} winner: {step['winner']}; overall best so far: "
              f"{self.data['best']['name']} ({self.data['best']['score']})")
