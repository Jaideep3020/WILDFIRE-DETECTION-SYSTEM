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
            if any(c["run_name"] == candidate["run_name"] for c in candidates):
                continue   # a variant identical to an earlier one (e.g. rgb + MiT-B0 is the baseline): listed once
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


# ----------------------------------------------------------------------------- explanatory ablation report
MODEL_DESCRIPTION = {
    "rgb": "RGB image only (the thermal image is ignored)",
    "thermal": "aligned thermal image only (RGB ignored)",
    "early": "early fusion: RGB, thermal and the valid mask stacked as 7 input channels into one encoder",
    "cmx": "CMX fusion: two encoders (RGB and thermal) with CMX feature rectification and cross-attention fusion at every stage",
    "cmx_gated": "gated CMX: as CMX, with the thermal branch scaled by the valid mask and the alignment reliability, so it falls back to RGB where thermal is invalid",
}
REGISTRATION_DESCRIPTION = {
    "provided": "the dataset's own hand-fitted homography",
    "rgb": "no thermal at all",
    "xoftr": "per-image XoFTR homography; thermal switched off for an image whose fit is rejected",
    "xoftr_fallback": "per-image XoFTR homography; a rejected fit falls back to the dataset's homography",
    "xoftr_pooled": "one XoFTR homography per dataset frame range (fitted to the matches of all its frames); falls back to the dataset's homography if rejected",
}
STEP_TEXT = {
    "baseline": ("Baseline", "The reference every other run is compared with.", None),
    "fusion": ("Ablation A: fusion model x encoder",
               "Varies HOW the thermal image enters the network and the size of the encoder. Alignment is held fixed to the dataset's "
               "homography, so differences come from fusion, not from alignment.", "baseline"),
    "registration": ("Ablation B: alignment variant",
                     "Varies HOW the thermal-to-RGB homography is obtained, using the best model that uses thermal from step A. "
                     "The reference alignment is the dataset's homography.", "fusion"),
    "preprocessing": ("Ablation C: thermal pre-processing",
                      "Varies the representation of the thermal image fed to the network: the colourised image as given, or "
                      "[grayscale, CLAHE-enhanced grayscale, gradient magnitude].", "registration"),
    "regularization": ("Ablation D: training regularisation",
                       "Varies two augmentations: random thermal dropout (default 0.15) and random RGB corruption (default 0.25).",
                       "preprocessing"),
}


def describe_change(overrides, reference, base):
    """Plain-language list of what differs between a run's overrides and a reference's (defaults from the config)."""
    parts = []
    for key in sorted(set(overrides) | set(reference)):
        new = overrides.get(key, get(base, key))
        old = reference.get(key, get(base, key))
        if new == old:
            continue
        if key == "model.name":
            parts.append(MODEL_DESCRIPTION.get(new, str(new)))
        elif key == "model.backbone":
            parts.append({"mit_b2": "MiT-B2 encoder (larger than MiT-B0)", "mit_b0": "MiT-B0 encoder"}.get(new, str(new)))
        elif key == "registration.method":
            parts.append("alignment: " + REGISTRATION_DESCRIPTION.get(new, str(new)))
        elif key == "registration.weights":
            parts.append("fine-tuned XoFTR weights" if new == "finetuned" else "pretrained XoFTR weights")
        elif key == "registration.clahe":
            parts.append("CLAHE contrast enhancement before matching" if new else "no CLAHE before matching")
        elif key == "data.thermal_repr":
            parts.append("thermal as [grayscale, CLAHE, gradient]" if new == "gray_clahe" else "thermal as given (colour)")
        elif key == "training.thermal_dropout":
            parts.append(f"thermal dropout {new} (was {old})")
        elif key == "training.rgb_corruption_probability":
            parts.append(f"RGB corruption probability {new} (was {old})")
        elif key == "training.batch_size":
            parts.append(f"batch size {new} (was {old}; smaller to fit the larger encoder)")
        else:
            parts.append(f"{key} = {new}")
    return "; ".join(parts) if parts else "same as the reference"


def _fmt(value, digits=4):
    if value in (None, ""):
        return "n/a"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _delta(value, reference):
    if value in (None, "", "None") or reference in (None, "", "None"):
        return "n/a"
    return f"{float(value) - float(reference):+.4f}"


def _read_csv_rows(path):
    if not Path(path).exists():
        return []
    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_ablation_report(root, state):
    """ABLATION_REPORT.md: explains the baseline, every ablation step, how each variant differs, with the measured numbers."""
    root = Path(root)
    rows = {r["run_name"]: r for r in collect_summary(root)}
    split = state.data.get("split", "graminoid")
    base = state.base
    steps = state.data.get("steps", {})
    L = ["# Ablation study report", "",
         "Generated by `steps/17_report.py` from the results in this folder. All numbers are measured values from `ablation_summary.csv`, "
         "`ablation_state.json`, `registration_summary.csv` and `robustness_summary.csv`; the explanations describe what each variant changes "
         "in the code. Differences are from **single runs (one seed each)**; small differences may be noise, and nothing here is a "
         "significance test.", "",
         "## 1. The baseline", "",
         "**Baseline = RGB-only, MiT-B0 encoder, SegFormer decoder** (`model.name = rgb`, `model.backbone = mit_b0`; run folder "
         f"`{split}_rgb_provided_b0_color`).", "",
         "- It sees **only the RGB image**. The thermal image, its alignment and the thermal pre-processing have no effect on it (the word "
         "`provided` in its name is just the default alignment setting and is ignored).",
         "- It is trained **exactly like every other variant**: same loss (class-weighted cross-entropy + 0.5 x Dice), optimiser (AdamW), "
         "schedule, crops, augmentation, early stopping, data splits and evaluation protocol. Only the factor named in each ablation step changes.",
         "- Why this baseline: it answers *what does RGB alone achieve on a burn site it has not seen?* Every claimed benefit of thermal, fusion or "
         "better alignment is therefore measured as a difference (**delta**) from this run, on the same site, with the same metric.",
         "- Smallest encoder (MiT-B0). Larger encoders and fusion are tested in ablation A, so a gain can be attributed to the factor changed.", ""]
    base_rows = [(n, r) for n, r in rows.items() if r.get("is_baseline") in ("True", True)]
    if base_rows:
        L += ["Measured baseline scores:", "", "| run | split | val mIoU | test mIoU | test macro-F1 | Active IoU | Smoldering IoU |", "|---|---|---|---|---|---|---|"]
        for name, r in base_rows:
            L.append(f"| {name} | {r['split']} | {_fmt(r['best_val_mIoU'])} | {_fmt(r['test_mIoU'])} | {_fmt(r['test_macro_F1'])} | "
                     f"{_fmt(r['test_IoU_active'])} | {_fmt(r['test_IoU_smoldering'])} |")
        L.append("")
    else:
        L += ["*The baseline has not been evaluated on the test site yet.*", ""]
    L += ["## 2. How to read the tables", "",
          "- **val mIoU** is used to choose winners; **test mIoU** is reported but never used for choices.",
          "- **Δ val vs origin** = this variant's validation mIoU minus that of the setting the step varied around (its *origin*).",
          "- **Δ test vs baseline** = test mIoU minus the baseline's test mIoU for the same site.",
          "- **Active IoU / Smoldering IoU** are the key fire classes (Active covers under 4% of pixels, so mIoU alone can hide failures on fire).", ""]

    n = 2
    for key in ("baseline", "fusion", "registration", "preprocessing", "regularization"):
        title, text, _ = STEP_TEXT[key]
        step = steps.get(key)
        n += 1
        L += [f"## {n}. {title}", "", text, ""]
        if not step:
            L += ["*Not run yet.*", ""]
            continue
        origin = step.get("origin", {"overrides": {}, "name": None, "score": None})
        if key != "baseline":
            L += [f"**Varied around:** `{origin.get('name')}` (validation mIoU {_fmt(origin.get('score'))}); each variant below changes the "
                  "listed factor(s) relative to it.", ""]
        L += ["| what differs from the origin | run | val mIoU | Δ val vs origin | test mIoU | Δ test vs baseline | Active IoU | Smoldering IoU | chosen |",
              "|---|---|---|---|---|---|---|---|---|"]
        for c in step.get("candidates", []):
            r = rows.get(c["run_name"], {})
            diff = "(the origin itself)" if c["run_name"] == origin.get("name") else describe_change(c["overrides"], origin.get("overrides", {}), base)
            if key == "baseline":
                diff = MODEL_DESCRIPTION["rgb"] + "; MiT-B0 encoder"
            L.append(f"| {diff} | `{c['run_name']}` | {_fmt(c['val_mIoU'])} | "
                     f"{_delta(c['val_mIoU'], origin.get('score')) if key != 'baseline' else 'n/a'} | {_fmt(r.get('test_mIoU'))} | "
                     f"{_delta(r.get('delta_test_mIoU_vs_baseline'), 0)} | "
                     f"{_fmt(r.get('test_IoU_active'))} | {_fmt(r.get('test_IoU_smoldering'))} | {'**yes**' if c['run_name'] == step.get('winner') else ''} |")
        winner = step.get("winner")
        if winner and key != "baseline":
            gain = next((c["val_mIoU"] for c in step["candidates"] if c["run_name"] == winner), None)
            L += ["", f"**Winner (best validation mIoU):** `{winner}`"
                      + (f", {_delta(gain, origin.get('score'))} validation mIoU relative to the origin." if gain is not None else ".")
                      + " Candidates that failed or were skipped show `n/a` (see `ablation_errors.csv`)."]
        L.append("")

    # registration quality study
    reg_rows = _read_csv_rows(root / "registration_summary.csv")
    n += 1
    L += [f"## {n}. Alignment quality (registration study)", "",
          "Measured in step 4, before any segmentation model: how each alignment variant behaves on every image. "
          "**Disagreement is not ground-truth error**: the dataset's homographies are themselves approximate, so it only measures "
          "how far a XoFTR homography is from the dataset's. A segmentation gain (ablation B) is the stronger evidence.", ""]
    if reg_rows:
        L += ["| split | method | XoFTR weights | CLAHE | frames | accepted | fallback to dataset | median disagreement (px) | 90th percentile (px) |",
              "|---|---|---|---|---|---|---|---|---|"]
        for r in reg_rows:
            L.append(f"| {r['split']} | {r['method']} | {r['weights']} | {r['clahe']} | {r['frames']} | {r['accepted']} | "
                     f"{r['fallback_to_supplied']} | {_fmt(r['median_disagreement_with_supplied_px'], 2)} | {_fmt(r['p90_disagreement_with_supplied_px'], 2)} |")
    else:
        L.append("*No registration table yet (run step 4).*")
    L.append("")

    # final comparison
    final = state.data.get("final", {})
    n += 1
    L += [f"## {n}. Final models versus the baseline", "",
          f"Final setting (winner of the ablation steps): `{final.get('overrides', state.data.get('best', {}).get('overrides'))}`.", ""]
    names = list(dict.fromkeys(final.get("baseline_runs", []) + final.get("final_runs", [])))
    if names:
        L += ["| run | split | role | val mIoU | test mIoU | Δ test vs baseline | Active IoU | Smoldering IoU |", "|---|---|---|---|---|---|---|---|"]
        for name in names:
            r = rows.get(name)
            if not r:
                continue
            role = "baseline" if name in final.get("baseline_runs", []) else "final"
            L.append(f"| `{name}` | {r['split']} | {role} | {_fmt(r['best_val_mIoU'])} | {_fmt(r['test_mIoU'])} | "
                     f"{_fmt(r.get('delta_test_mIoU_vs_baseline'))} | {_fmt(r['test_IoU_active'])} | {_fmt(r['test_IoU_smoldering'])} |")
    else:
        L.append("*Final runs not done yet (step 15).*")
    L.append("")

    # robustness
    rob = _read_csv_rows(root / "robustness_summary.csv")
    n += 1
    L += [f"## {n}. Robustness", "",
          "The test site is re-scored with synthetic fog, smoke, darkness or blur applied to the RGB image, and with thermal switched off. "
          "Alignment is fixed and labels are unchanged. These are stress tests, **not** evidence about real smoke. "
          "**Δ vs clean** compares each row with the same run's clean test mIoU.", ""]
    clean = {name: rows[name]["test_mIoU"] for name in rows}
    if rob:
        L += ["| run | corruption | level | test mIoU | Δ vs clean | Active IoU |", "|---|---|---|---|---|---|"]
        for r in rob:
            L.append(f"| `{r['run_name']}` | {r['corruption']} | {r['severity']} | {_fmt(r['test_mIoU'])} | "
                     f"{_delta(r['test_mIoU'], clean.get(r['run_name']))} | {_fmt(r['test_IoU_active'])} |")
    else:
        L.append("*No robustness results yet (step 16).*")
    L += ["", "## Notes", "",
          "- One seed per experiment; with 951 labelled images and a held-out-site test, run-to-run variation can exceed small differences.",
          "- Variants are compared on one factor at a time, around the best setting found so far, so the ablation is sequential, not a full grid.",
          "- Model and variant definitions: `xoftr/wildfire/model.py`, `xoftr/wildfire/study.py`; hyperparameters: `docs/HYPERPARAMETERS.md`.", ""]
    text = "\n".join(L)
    retry_io(lambda: (root / "ABLATION_REPORT.md").write_text(text, encoding="utf-8"))
    return root / "ABLATION_REPORT.md"


# ----------------------------------------------------------------------------- the single README results table
RESULTS_START, RESULTS_END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


def results_table_markdown(root):
    """ONE table: the final model and the baseline on every evaluated split. None if the final runs are not done."""
    root = Path(root)
    state_path = root / "ablation_state.json"
    if not state_path.exists():
        return None
    final = read_json(state_path).get("final") or {}
    rows = {r["run_name"]: r for r in collect_summary(root)}
    baseline_names = set(final.get("baseline_runs", []))
    names = [n for n in dict.fromkeys(final.get("baseline_runs", []) + final.get("final_runs", [])) if n in rows]
    if not names:
        return None
    names.sort(key=lambda n: (rows[n]["split"], n not in baseline_names))
    lines = ["| Run | Split | Role | Model | Encoder | Alignment | Val mIoU | Test mIoU | Test macro-F1 | Active IoU | Smoldering IoU | Δ test mIoU vs baseline |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name in names:
        r = rows[name]
        alignment = r["registration"] + (f" ({r['xoftr_weights']})" if str(r["registration"]).startswith("xoftr") else "")
        if r["model"] == "rgb":
            alignment = "none (RGB-only)"
        lines.append(f"| `{name}` | {r['split']} | {'baseline' if name in baseline_names else 'final'} | {r['model']} | "
                     f"{str(r['backbone']).replace('mit_', 'MiT-').upper().replace('MIT-', 'MiT-')} | {alignment} | "
                     f"{_fmt(r['best_val_mIoU'])} | {_fmt(r['test_mIoU'])} | {_fmt(r['test_macro_F1'])} | "
                     f"{_fmt(r['test_IoU_active'])} | {_fmt(r['test_IoU_smoldering'])} | {_delta(r.get('delta_test_mIoU_vs_baseline'), 0)} |")
    return "\n".join(lines)


def update_readme_results(readme_path, table, source_note):
    """Replace the content between the RESULTS markers in the README. Returns True if updated."""
    path = Path(readme_path)
    if table is None or not path.is_file():
        return False
    text = path.read_text(encoding="utf-8")
    if RESULTS_START not in text or RESULTS_END not in text:
        return False
    head, rest = text.split(RESULTS_START, 1)
    _, tail = rest.split(RESULTS_END, 1)
    block = f"{RESULTS_START}\n{table}\n\n{source_note}\n{RESULTS_END}"
    path.write_text(head + block + tail, encoding="utf-8")
    return True
