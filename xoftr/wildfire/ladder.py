"""The ablation ladder: separate ablation studies, run one at a time, from a plain baseline upwards.

A1 trains a VANILLA baseline (no special techniques). Every later study starts from the setting the previous
study carried forward, tries its changes, and keeps a change only if it helps. The main target is
**Active-fire recall** (missed fire is the dangerous error), guarded so that recall is not bought by
flooding the image with false fire:

  a variant is eligible if   val Active precision >= origin - max_precision_drop
                        and   val mIoU             >= origin - max_miou_drop
  the eligible variant with the highest val Active recall wins (ties: Active F1),
  but it replaces the origin only if it gains at least min_recall_gain recall.

All choices use VALIDATION scores; test scores are reported in the tables and never used to choose.

Results:
  <output_root>/<run_name>/                  one folder per trained run (shared, so identical runs are reused)
  <output_root>/studies/ladder_state.json    what each study tried and carried forward
  <output_root>/studies/<A?_name>/comparison_table.md / .csv   one table per study
  <output_root>/studies/MASTER_COMPARISON.md / .csv            one row per study winner
"""
from __future__ import annotations

import argparse
import copy
import json
import traceback
from pathlib import Path

from . import progress, study
from .common import digest, normalize_config, read_json, run_dir, write_json

# ----------------------------------------------------------------------------- the vanilla starting point
VANILLA = {                                   # "no special techniques"
    "model.name": "early",                    # plain RGB + thermal stacked at the input
    "model.backbone": "mit_b0",
    "registration.method": "provided",        # the dataset's own homography
    "data.thermal_repr": "color",
    "data.fire_crop_probability": 0.0,        # random crops only
    "data.flip": True,                        # flips are the only augmentation
    "training.loss": "ce",                    # plain cross-entropy ...
    "training.class_weights": False,          # ... without class weights
    "training.dice_weight": 0.0,
    "training.tversky_weight": 0.0,
    "training.thermal_dropout": 0.0,
    "training.rgb_corruption_probability": 0.0,
}
BASELINE_RGB = {**VANILLA, "model.name": "rgb"}   # the reference every Δ-vs-baseline is measured against

# ----------------------------------------------------------------------------- the studies
# Each study: groups run in order; inside a group the variants are alternatives around the current origin,
# and the group's winner becomes the origin of the next group (so changes accumulate step by step).
# A variant is {"label": text, "set": overrides, optional "reference": True (shown, never chosen)}.
def V(label, quick=True, reference=False, **overrides):
    return {"label": label, "set": {k.replace("__", "."): v for k, v in overrides.items()}, "quick": quick,
            "reference": reference}


STUDIES = {
    "A1": {"folder": "A1_baseline", "title": "Baseline and matching pairs",
           "question": "What does a plain model reach with no special techniques, with RGB only and with RGB+thermal?"},
    "A2": {"folder": "A2_hyperparams", "title": "Training hyperparameters",
           "question": "Which learning rate, batch size and crop size suit the vanilla multimodal model?",
           "groups": [("learning rate", [V("learning rate 3e-5", quick=False, training__learning_rate=3e-5),
                                         V("learning rate 1.2e-4", training__learning_rate=1.2e-4)]),
                      ("batch size", [V("batch size 4", quick=False, training__batch_size=4),
                                      V("batch size 16", quick=False, training__batch_size=16)]),
                      ("crop size", [V("crop 384 px", quick=False, data__crop_size=384),
                                     V("crop 640 px", quick=False, data__crop_size=640)])]},
    "A3": {"folder": "A3_loss_recall", "title": "Loss and class imbalance (recall)",
           "question": "Which loss terms and sampling make the model miss less fire? (Active is under 4% of pixels.)",
           "groups": [("class weights", [V("+ class weights (inverse sqrt frequency)", training__class_weights=True)]),
                      ("Dice", [V("+ Dice loss (weight 0.5)", training__dice_weight=0.5)]),
                      ("focal", [V("cross-entropy -> focal loss (gamma 2)", training__loss="focal")]),
                      ("Tversky", [V("+ Tversky loss on fire classes (alpha 0.3, beta 0.7)", training__tversky_weight=0.5)]),
                      ("fire-centred crops", [V("+ fire-centred crops (50%)", data__fire_crop_probability=0.5)])]},
    "A4": {"folder": "A4_preprocessing", "title": "Pre-processing",
           "question": "Does thermal pre-processing or a different working resolution help?",
           "groups": [("thermal representation", [V("thermal: grayscale + CLAHE + gradient", data__thermal_repr="gray_clahe")]),
                      ("working resolution", [V("working long side 1024 px", quick=False, data__working_long_side=1024),
                                              V("working long side 1600 px", quick=False, data__working_long_side=1600)])]},
    "A5": {"folder": "A5_fusion", "title": "Fusion architecture",
           "question": "How should the thermal image enter the network?",
           "groups": [("fusion", [V("CMX fusion (cross-modal feature rectification)", quick=False, model__name="cmx"),
                                  V("gated CMX (thermal scaled by validity and alignment reliability)", model__name="cmx_gated"),
                                  V("thermal only (reference)", quick=False, reference=True, model__name="thermal")])]},
    "A6": {"folder": "A6_alignment", "title": "Alignment (XoFTR)",
           "question": "Does XoFTR alignment beat the dataset's homography?",
           "groups": [("alignment", [V("XoFTR per image, fallback to dataset homography", registration__method="xoftr_fallback"),
                                     V("XoFTR pooled per frame range", quick=False, registration__method="xoftr_pooled"),
                                     V("XoFTR fallback, fine-tuned weights", quick=False,
                                       registration__method="xoftr_fallback", registration__weights="finetuned"),
                                     V("XoFTR pooled, fine-tuned weights", quick=False,
                                       registration__method="xoftr_pooled", registration__weights="finetuned"),
                                     V("XoFTR fallback, CLAHE before matching", quick=False,
                                       registration__method="xoftr_fallback", registration__clahe=True)])]},
    "A7": {"folder": "A7_robustness", "title": "Robustness training (smoke / low visibility)",
           "question": "Do thermal dropout and RGB corruption training keep recall up under smoke and fog?",
           "robust": True,
           "groups": [("thermal dropout", [V("+ thermal dropout (15%)", training__thermal_dropout=0.15)]),
                      ("RGB corruption", [V("+ RGB corruption augmentation (25%: fog, dark, blur)",
                                            training__rgb_corruption_probability=0.25)])]},
    "A8": {"folder": "A8_encoder", "title": "Encoder size",
           "question": "Does a larger encoder (MiT-B2) help?", "groups": "encoder"},
    "A9": {"folder": "A9_threshold", "title": "Alarm threshold (no training)",
           "question": "Which Active-fire probability threshold reaches the recall target, and what precision does it cost?"},
}
ORDER = list(STUDIES)
FINAL = {"folder": "FINAL", "title": "Final model versus baseline"}

KEY_TEXT = {"model.name": "fusion model", "model.backbone": "encoder", "registration.method": "alignment",
            "registration.weights": "XoFTR weights", "registration.clahe": "CLAHE before matching",
            "data.thermal_repr": "thermal representation", "data.fire_crop_probability": "fire-centred crops",
            "data.crop_size": "crop size", "data.working_long_side": "working resolution", "training.loss": "loss",
            "training.class_weights": "class weights", "training.dice_weight": "Dice weight",
            "training.tversky_weight": "Tversky weight", "training.learning_rate": "learning rate",
            "training.batch_size": "batch size", "training.thermal_dropout": "thermal dropout",
            "training.rgb_corruption_probability": "RGB corruption"}


# ----------------------------------------------------------------------------- configs and run names
def configure(base, overrides, split, epochs):
    """Config for one ladder run. The run name ends in a digest of every setting that changes training,
    so the same setting reached from two studies is trained once and reused."""
    cfg = study.apply(base, overrides)
    cfg["split"] = split
    cfg["training"]["epochs"] = int(epochs)
    cfg["run_name"] = "pending"
    cfg = normalize_config(cfg)
    key = {"seed": cfg["seed"], "training": cfg["training"],
           "data": {k: v for k, v in cfg["data"].items() if k != "num_workers"},
           "model": {k: v for k, v in cfg["model"].items() if k != "pretrained_file"},
           "registration": {k: v for k, v in cfg["registration"].items() if k != "checkpoint"}}
    reg = cfg["registration"]["method"] + ("-ft" if cfg["registration"].get("weights") == "finetuned" else "")
    cfg["run_name"] = "_".join(["L", split, cfg["model"]["name"], reg, cfg["model"]["backbone"].replace("mit_", ""),
                                cfg["data"]["thermal_repr"], f"e{epochs}", digest(key)[:8]])
    return cfg


def describe(overrides, reference):
    changes = [f"{KEY_TEXT.get(k, k)} {reference.get(k, '-')} -> {v}" for k, v in sorted(overrides.items())
               if reference.get(k, "<unset>") != v]
    return "; ".join(changes) or "(no change)"


# ----------------------------------------------------------------------------- metrics
def _metrics_file(cfg, label):
    path = run_dir(cfg) / "evaluation" / label / "metrics.json"
    return read_json(path) if path.exists() else None


def summary(metrics):
    """The numbers every comparison table shows, from one metrics.json."""
    if metrics is None:
        return None
    full = metrics["full_rgb"]
    active, smoldering = full["per_class"]["active"], full["per_class"]["smoldering"]
    frames = metrics["frame_detection"]["active"]
    fire_frames = frames["TP"] + frames["FN"]
    return {"active_recall": active["recall"], "active_precision": active["precision"], "active_F1": active["F1"],
            "active_IoU": active["IoU"], "smoldering_recall": smoldering["recall"], "smoldering_IoU": smoldering["IoU"],
            "mIoU": full["mIoU"], "macro_Dice": full["macro_Dice"],
            "missed_fire_frames": frames["FN"] / fire_frames if fire_frames else None}


def run_one(cfg, robust=None):
    """Train + evaluate (validation and test) one setting; returns its metric summaries."""
    score = study.run_experiment(cfg, stage="all")
    entry = {"run_name": cfg["run_name"], "ok": score is not None,
             "val": summary(_metrics_file(cfg, "val_calibration")), "test": summary(_metrics_file(cfg, "test"))}
    if entry["ok"] and entry["val"] is None:
        entry["ok"] = False
    if robust and entry["ok"]:
        from .evaluate import evaluate
        records, recalls = None, [entry["val"]["active_recall"]]
        for kind, severity in robust:
            label = f"val_{kind}_{severity:g}_screen"
            if _metrics_file(cfg, label) is None:
                try:
                    records = records or study.prepare(cfg)
                    evaluate(cfg, records, split="val", corruption=kind, severity=severity, output_suffix="_screen",
                             save_outputs=False, use_calibrated=False)
                except Exception as error:
                    traceback.print_exc()
                    study.log_error(cfg["output_root"], cfg["run_name"], label, f"{type(error).__name__}: {error}")
                finally:
                    study.free_memory()
            s = summary(_metrics_file(cfg, label))
            entry["val"][f"{kind}_active_recall"] = s["active_recall"] if s else None
            recalls.append(s["active_recall"] if s else None)
        entry["val"]["robust_recall"] = (sum(recalls) / len(recalls)) if None not in recalls else None
    return entry


def score_of(entry, robust):
    return (entry["val"] or {}).get("robust_recall" if robust else "active_recall")


def choose(origin, candidates, rules, robust=False):
    """Pick the winner by the recall rule (see the module docstring). Returns (winner, reasons per run)."""
    reasons, eligible = {}, []
    o = origin["val"]
    for c in candidates:
        if c is origin:
            continue
        v = c["val"]
        if c.get("reference"):
            reasons[c["run_name"]] = "reference only"
        elif not c["ok"] or v is None or score_of(c, robust) is None:
            reasons[c["run_name"]] = "failed or skipped"
        elif o["active_precision"] is not None and (v["active_precision"] or 0) < o["active_precision"] - rules["max_precision_drop"]:
            reasons[c["run_name"]] = f"rejected: Active precision fell more than {rules['max_precision_drop']}"
        elif o["mIoU"] is not None and (v["mIoU"] or 0) < o["mIoU"] - rules["max_miou_drop"]:
            reasons[c["run_name"]] = f"rejected: mIoU fell more than {rules['max_miou_drop']}"
        else:
            eligible.append(c)
    winner = origin
    if eligible:
        best = max(eligible, key=lambda c: (score_of(c, robust), c["val"]["active_F1"] or 0))
        base_score = score_of(origin, robust)
        if base_score is None or score_of(best, robust) - base_score >= rules["min_recall_gain"]:
            winner = best
        for c in eligible:
            reasons[c["run_name"]] = ("chosen" if c is winner else
                                      f"not chosen: recall gain below {rules['min_recall_gain']}" if c is best
                                      else "not chosen: lower recall")
    reasons[origin["run_name"]] = "chosen (kept)" if winner is origin else "replaced"
    return winner, reasons


# ----------------------------------------------------------------------------- state
class Ladder:
    def __init__(self, base, split):
        self.base, self.split = base, split
        self.root = Path(base["output_root"]) / "studies"
        self.path = self.root / "ladder_state.json"
        self.data = read_json(self.path) if self.path.exists() else {}
        if self.data and self.data.get("split") != split:
            raise SystemExit(f"The ablation studies so far used split {self.data.get('split')!r}, not {split!r}. "
                             "Use the same --split for every study (default graminoid).")
        self.data.setdefault("split", split)
        self.data.setdefault("studies", {})

    def save(self):
        write_json(self.path, self.data)

    def rules(self):
        return self.base["ladder"]

    def screen_epochs(self):
        return int(self.base["ladder"]["screen_epochs"])

    def current(self):
        """Overrides carried forward by the last finished study (A1's multimodal vanilla model at the start)."""
        for sid in reversed(ORDER):
            s = self.data["studies"].get(sid, {})
            if s.get("done") and s.get("carried_forward") is not None:
                return copy.deepcopy(s["carried_forward"])
        return None

    def require(self, sid, allow_skip):
        index = ORDER.index(sid)
        missing = [p for p in ORDER[:index] if not self.data["studies"].get(p, {}).get("done")]
        if sid != "A1" and "A1" in missing:
            raise SystemExit("Run the baseline study first:  python ablations/run_study.py A1")
        if missing and not allow_skip:
            raise SystemExit(f"Earlier studies not finished: {', '.join(missing)}. Run them in order, "
                             "or pass --allow-skip to start from the last finished study.")

    def baseline_val(self):
        a1 = self.data["studies"].get("A1", {})
        rgb = next((c for c in a1.get("candidates", []) if c.get("role") == "baseline"), None)
        return (rgb or {}).get("val")


# ----------------------------------------------------------------------------- tables
COLUMNS = [("val", "active_recall", "Val Active recall"), ("val", "active_precision", "Val Active precision"),
           ("val", "active_F1", "Val Active F1/Dice"), ("val", "active_IoU", "Val Active IoU"),
           ("val", "smoldering_recall", "Val Smoldering recall"), ("val", "mIoU", "Val mIoU"),
           ("val", "macro_Dice", "Val macro Dice"), ("val", "missed_fire_frames", "Val missed fire frames"),
           ("test", "active_recall", "Test Active recall"), ("test", "active_precision", "Test Active precision"),
           ("test", "mIoU", "Test mIoU"), ("test", "missed_fire_frames", "Test missed fire frames")]


def fmt(value):
    return "n/a" if value is None else (f"{value:+.4f}" if isinstance(value, str) else f"{value:.4f}")


def delta(a, b):
    return None if a is None or b is None else a - b


def write_table(folder, title, intro, rows, extra_columns=()):
    """rows: dicts with group, change, run_name, val, test, d_origin, d_baseline, status (+ extra columns)."""
    folder.mkdir(parents=True, exist_ok=True)
    head = ["Group", "What changed", *[c[2] for c in COLUMNS], *[c[1] for c in extra_columns],
            "Δ val recall vs origin", "Δ val recall vs baseline", "Status", "Run"]
    lines = [f"# {title}", "", *intro, "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    csv_rows = []
    for r in rows:
        values = [(r.get(part) or {}).get(key) for part, key, _ in COLUMNS]
        extra = [(r.get("val") or {}).get(key) for key, _ in extra_columns]
        d_o, d_b = r.get("d_origin"), r.get("d_baseline")
        lines.append("| " + " | ".join([r["group"], r["change"], *[fmt(v) for v in values], *[fmt(v) for v in extra],
                                       "n/a" if d_o is None else f"{d_o:+.4f}", "n/a" if d_b is None else f"{d_b:+.4f}",
                                       f"**{r['status']}**" if r["status"].startswith("chosen") else r["status"],
                                       f"`{r['run_name']}`"]) + " |")
        csv_rows.append({"group": r["group"], "change": r["change"],
                         **{label: v for (_, _, label), v in zip(COLUMNS, values)},
                         **{label: v for (_, label), v in zip(extra_columns, extra)},
                         "delta_val_recall_vs_origin": d_o, "delta_val_recall_vs_baseline": d_b,
                         "status": r["status"], "run_name": r["run_name"]})
    lines += ["", "Validation scores choose; test scores are shown for information only. Single runs (one seed): "
              "differences below about 0.01 may be noise. 'Missed fire frames' = share of images with Active fire "
              "in which no Active region was raised."]
    (folder / "comparison_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    study.write_csv(folder / "comparison_table.csv", csv_rows)
    print(f"\nComparison table: {folder / 'comparison_table.md'}")


RULE_TEXT = ("**Selection rule (validation only):** highest Active-fire recall among variants whose Active precision "
             "drops by at most {max_precision_drop} and mIoU by at most {max_miou_drop} versus the origin; a change is "
             "kept only if it gains at least {min_recall_gain} recall. Ties: Active F1.")


# ----------------------------------------------------------------------------- the studies
def study_a1(ladder, args, tracker):
    folder = ladder.root / STUDIES["A1"]["folder"]
    folder.mkdir(parents=True, exist_ok=True)
    epochs = ladder.screen_epochs()
    intro = [STUDIES["A1"]["question"], "",
             "**Vanilla** = MiT-B0 encoder, plain cross-entropy (no class weights, no Dice), random crops and flips only, "
             "no thermal dropout, no RGB corruption, colour thermal, the dataset's homography for alignment. "
             f"{epochs} epochs.", "",
             "- **Baseline (RGB only)**: every later Δ-vs-baseline is measured against it.",
             "- **Vanilla multimodal (RGB + thermal stacked)**: carried forward to A2, so later studies can add "
             "fusion, alignment and thermal pre-processing step by step."]
    matching = None
    if not args.no_matching:
        if study.xoftr_available():
            print("\n[A1] XoFTR matching pairs for every image (pretrained weights)")
            from .registration import registration_summary
            cfg = study.configure(ladder.base, {"registration.method": "xoftr"}, ladder.split)
            try:
                matching = registration_summary(study.prepare(cfg))
                write_json(folder / "matching_summary.json", matching)
                tracker.item("matching pairs", "done", matching)
            except Exception as error:
                traceback.print_exc()
                tracker.item("matching pairs", "failed", f"{type(error).__name__}: {error}")
        else:
            print("[A1] weights/weights_xoftr_640.ckpt missing: matching pairs skipped (needed again in A6)")
            tracker.item("matching pairs", "skipped", "XoFTR checkpoint missing")
    if matching:
        intro += ["", "**XoFTR matching pairs (pretrained, every image):** "
                  + ", ".join(f"{k.replace('_', ' ')} {v if not isinstance(v, float) else round(v, 2)}"
                              for k, v in matching.items()) + ". Saved under `matching_pairs/` and `preprocessed/`."]
    candidates = []
    for role, label, overrides in (("baseline", "Baseline: RGB only (vanilla)", BASELINE_RGB),
                                   ("multimodal", "Vanilla multimodal: RGB + thermal stacked", VANILLA)):
        cfg = configure(ladder.base, overrides, ladder.split, epochs)
        entry = {**run_one(cfg), "role": role, "label": label, "overrides": dict(overrides)}
        candidates.append(entry)
        tracker.item(entry["run_name"], "done" if entry["ok"] else "failed", _short(entry))
    rgb, multi = candidates
    b = rgb["val"] or {}
    rows = [{"group": "baseline", "change": c["label"], "run_name": c["run_name"], "val": c["val"], "test": c["test"],
             "d_origin": None, "d_baseline": delta((c["val"] or {}).get("active_recall"), b.get("active_recall")),
             "status": ("reference (baseline)" if c is rgb else "chosen (carried forward)") if c["ok"] else "failed"}
            for c in candidates]
    write_table(folder, f"A1 - {STUDIES['A1']['title']}", intro, rows)
    record = {"title": STUDIES["A1"]["title"], "candidates": candidates, "done": bool(multi["ok"] and rgb["ok"]),
              "carried_forward": dict(VANILLA), "winner": multi["run_name"], "matching": matching}
    ladder.data["studies"]["A1"] = record
    ladder.save()
    if not record["done"]:
        raise SystemExit("A1 did not finish (see ablation_errors.csv); fix the problem and rerun A1.")


def _short(entry):
    v = entry.get("val") or {}
    return f"val Active recall {v.get('active_recall')}, mIoU {v.get('mIoU')}" if entry["ok"] else "failed"


def study_groups(ladder, sid, args, tracker):
    spec = STUDIES[sid]
    folder = ladder.root / spec["folder"]
    rules, robust = ladder.rules(), (ladder.rules()["robust_val"] if spec.get("robust") else None)
    epochs = ladder.screen_epochs()
    record = ladder.data["studies"].setdefault(sid, {"title": spec["title"]})
    if "start" not in record:   # fixed the first time, so reruns are deterministic
        record["start"] = ladder.current()
        ladder.save()
    origin_overrides = copy.deepcopy(record["start"])
    groups = spec["groups"]
    if groups == "encoder":
        batch = origin_overrides.get("training.batch_size", ladder.base["training"]["batch_size"])
        groups = [("encoder", [V("MiT-B0 -> MiT-B2 (batch size halved)", model__backbone="mit_b2",
                                 training__batch_size=max(1, batch // 2))])]
    baseline = ladder.baseline_val() or {}
    origin = {**run_one(configure(ladder.base, origin_overrides, ladder.split, epochs), robust),
              "label": "origin", "overrides": origin_overrides}
    if not origin["ok"]:
        raise SystemExit(f"The starting setting of {sid} ({origin['run_name']}) failed; see ablation_errors.csv.")
    rows, group_records = [], []
    start_text = describe(origin_overrides, VANILLA)
    for group, variants in groups:
        if args.quick:
            variants = [v for v in variants if v["quick"]]
        if not variants:
            continue
        candidates = [origin]
        for v in variants:
            overrides = {**origin["overrides"], **v["set"]}
            cfg = configure(ladder.base, overrides, ladder.split, epochs)
            if any(c["run_name"] == cfg["run_name"] for c in candidates):
                continue    # the variant equals the current origin
            entry = {**run_one(cfg, robust), "label": v["label"], "overrides": overrides, "reference": v["reference"]}
            candidates.append(entry)
            tracker.item(entry["run_name"], "done" if entry["ok"] else "failed", _short(entry))
        winner, reasons = choose(origin, candidates, rules, robust=bool(robust))
        for c in candidates:
            rows.append({"group": group, "change": "origin of this group" if c is origin else c["label"],
                         "run_name": c["run_name"], "val": c["val"], "test": c["test"],
                         "d_origin": delta(score_of(c, bool(robust)), score_of(origin, bool(robust))),
                         "d_baseline": delta((c["val"] or {}).get("active_recall"), baseline.get("active_recall")),
                         "status": reasons.get(c["run_name"], "")})
        group_records.append({"group": group, "origin": origin["run_name"], "winner": winner["run_name"],
                              "candidates": candidates})
        origin = winner
    extra = [(f"{kind}_active_recall", f"Val Active recall under {kind} {sev:g}") for kind, sev in robust] + \
            [("robust_recall", "Val mean recall (clean + corrupted)")] if robust else ()
    intro = [spec["question"], "",
             f"**Starts from** the setting A{int(sid[1]) - 1} carried forward (`{origin_overrides.get('model.name')}` model); "
             f"differences from vanilla: {start_text}.", "",
             "Groups run in order: the winner of each group is the origin of the next, so kept changes accumulate.",
             RULE_TEXT.format(**rules) + (" In this study recall is the mean of clean and corrupted validation "
                                          "(" + ", ".join(f"{k} {s:g}" for k, s in robust) + ")." if robust else ""),
             f"{epochs} epochs per run."]
    if args.quick:
        intro.append("**Quick mode:** only a subset of the variants was run.")
    intro += ["", f"**Carried forward to the next study:** `{origin['run_name']}` "
              f"({describe(origin['overrides'], record['start'])})."]
    write_table(folder, f"{sid} - {spec['title']}", intro, rows, extra_columns=extra)
    record.update(groups=group_records, winner=origin["run_name"], carried_forward=origin["overrides"],
                  winner_val=origin["val"], winner_test=origin["test"], done=True, quick=bool(args.quick))
    ladder.save()
    print(f"\n>>> {sid} carries forward {origin['run_name']}  (val Active recall {origin['val']['active_recall']})")


def threshold_rows(val_curve, test_curve, targets):
    """Threshold choices from the validation PR curve of the Active class; the same bin is read on test."""
    import numpy as np
    rows = []
    vp, vr = np.asarray(val_curve["precision"]), np.asarray(val_curve["recall"])
    tp, tr = (np.asarray(test_curve["precision"]), np.asarray(test_curve["recall"])) if test_curve else (None, None)
    thresholds = np.asarray(val_curve["threshold"])
    f1 = 2 * vp * vr / np.maximum(vp + vr, 1e-8)
    picks = [("best F1 on validation", int(f1.argmax()))]
    for target in targets:
        reach = np.where(vr >= target)[0]   # thresholds run from 1 down to 0, so recall only grows
        if len(reach):
            picks.append((f"recall target {target:.2f}", int(reach[0])))
    for label, i in picks:
        rows.append({"label": label, "threshold": float(thresholds[i]), "val_recall": float(vr[i]),
                     "val_precision": float(vp[i]),
                     "test_recall": float(tr[i]) if tr is not None else None,
                     "test_precision": float(tp[i]) if tp is not None else None})
    return rows


def study_a9(ladder, args, tracker):
    folder = ladder.root / STUDIES["A9"]["folder"]
    start = ladder.current()
    cfg = configure(ladder.base, start, ladder.split, ladder.screen_epochs())
    val_curve = run_dir(cfg) / "evaluation" / "val_calibration" / "active_pr.json"
    if not val_curve.exists():
        run_one(cfg)
    if not val_curve.exists():
        raise SystemExit(f"No validation PR curve for {cfg['run_name']}; it needs a trained and evaluated model.")
    curve = read_json(val_curve)
    if curve["approximate_average_precision"] is None:
        raise SystemExit("Validation has no Active-fire pixels, so no threshold can be chosen.")
    test_path = run_dir(cfg) / "evaluation" / "test" / "active_pr.json"
    target = args.recall_target if args.recall_target is not None else ladder.rules()["recall_target"]
    targets = sorted({0.80, 0.85, 0.90, 0.95, round(target, 2)})
    rows = threshold_rows(curve, read_json(test_path) if test_path.exists() else None, targets)
    argmax = summary(_metrics_file(cfg, "val_calibration")) or {}
    test_argmax = summary(_metrics_file(cfg, "test")) or {}
    chosen = next((r for r in rows if r["label"] == f"recall target {target:.2f}"), None)
    lines = [f"# A9 - {STUDIES['A9']['title']}", "", STUDIES["A9"]["question"], "",
             f"Model: `{cfg['run_name']}` (carried forward by the previous study). No training: the rule "
             "'Active wherever P(Active) >= threshold' is applied on top of the segmentation. The threshold is chosen "
             "on the validation precision-recall curve; the same threshold is read on the test curve.", "",
             "| Rule | Threshold | Val Active recall | Val Active precision | Test Active recall | Test Active precision | Status |",
             "|---|---|---|---|---|---|---|",
             f"| argmax (no threshold; as in A1-A8) | - | {fmt(argmax.get('active_recall'))} | {fmt(argmax.get('active_precision'))} "
             f"| {fmt(test_argmax.get('active_recall'))} | {fmt(test_argmax.get('active_precision'))} | origin |"]
    for r in rows:
        status = "**chosen**" if r is chosen else ""
        lines.append(f"| {r['label']} | {r['threshold']:.3f} | {fmt(r['val_recall'])} | {fmt(r['val_precision'])} "
                     f"| {fmt(r['test_recall'])} | {fmt(r['test_precision'])} | {status} |")
    if chosen is None:
        lines += ["", f"The validation curve never reaches recall {target:.2f}; no threshold is carried forward "
                  "(the final model uses argmax)."]
    lines += ["", "Pixel-level values from 1000-bin precision-recall histograms (approximate). Lower thresholds "
              "raise recall and cost precision: the precision column is the price of fewer missed fires."]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "comparison_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    study.write_csv(folder / "comparison_table.csv", [{"rule": "argmax", "threshold": None,
                                                       "val_recall": argmax.get("active_recall"),
                                                       "val_precision": argmax.get("active_precision"),
                                                       "test_recall": test_argmax.get("active_recall"),
                                                       "test_precision": test_argmax.get("active_precision")}] +
                    [{"rule": r["label"], **{k: v for k, v in r.items() if k != "label"}} for r in rows])
    ladder.data["studies"]["A9"] = {"title": STUDIES["A9"]["title"], "done": True, "carried_forward": start,
                                    "winner": cfg["run_name"], "recall_target": target, "rows": rows,
                                    "threshold": chosen["threshold"] if chosen else None,
                                    "winner_val": argmax, "winner_test": test_argmax}
    ladder.save()
    tracker.item("threshold", "done", f"threshold {chosen['threshold'] if chosen else None} for recall {target}")
    print(f"\nComparison table: {folder / 'comparison_table.md'}")


def run_final(ladder, args, tracker):
    """Baseline vs the carried-forward model at full epochs on the requested sites, robustness, master table."""
    from .evaluate import evaluate
    winner = ladder.current()
    if winner is None:
        raise SystemExit("No study has finished yet. Start with:  python ablations/run_study.py A1")
    threshold = ladder.data["studies"].get("A9", {}).get("threshold")
    epochs = ladder.base["training"]["epochs"]
    final = {"winner_overrides": winner, "threshold": threshold, "epochs": epochs, "runs": []}
    for split in study.split_list(args.split):
        for role, overrides in (("baseline", BASELINE_RGB), ("final", winner)):
            cfg = configure(ladder.base, overrides, split, epochs)
            score = study.run_experiment(cfg, stage="all", save_predictions=(role == "final"))
            entry = {"split": split, "role": role, "run_name": cfg["run_name"], "ok": score is not None,
                     "test": summary(_metrics_file(cfg, "test")), "val": summary(_metrics_file(cfg, "val_calibration"))}
            if entry["ok"]:
                study.robustness(cfg, tracker)
                entry["smoke_0.6"] = summary(_metrics_file(cfg, "test_smoke_0.6_fixed_alignment"))
                entry["thermal_off"] = summary(_metrics_file(cfg, "test_thermal_off_1_fixed_alignment"))
                if role == "final" and threshold is not None:
                    tcfg = copy.deepcopy(cfg)
                    tcfg["evaluation"]["active_threshold"] = threshold
                    if _metrics_file(cfg, "test_recall_threshold") is None:
                        try:
                            evaluate(tcfg, study.prepare(cfg), output_suffix="_recall_threshold", save_outputs=False)
                        except Exception as error:
                            traceback.print_exc()
                            study.log_error(cfg["output_root"], cfg["run_name"], "recall_threshold", str(error))
                    entry["test_threshold"] = summary(_metrics_file(cfg, "test_recall_threshold"))
            final["runs"].append(entry)
            tracker.item(f"{role}:{cfg['run_name']}", "done" if entry["ok"] else "failed", _short({**entry, "val": entry["test"]}))
    ladder.data["final"] = final
    ladder.save()
    write_master(ladder)


def write_master(ladder):
    """One table with the winner of every study (validation) and the final runs (test)."""
    folder = ladder.root / FINAL["folder"]
    folder.mkdir(parents=True, exist_ok=True)
    studies = ladder.data["studies"]
    base_val = ladder.baseline_val() or {}
    rows = []
    a1 = studies.get("A1", {})
    for c in a1.get("candidates", []):
        rows.append(("A1", c["label"], c["run_name"], c.get("val"), c.get("test")))
    for sid in ORDER[1:8]:
        s = studies.get(sid)
        if s and s.get("done"):
            rows.append((sid, f"{s['title']}: {describe(s['carried_forward'], s.get('start') or {})}",
                         s["winner"], s.get("winner_val"), s.get("winner_test")))
    a9 = studies.get("A9")
    if a9 and a9.get("done"):
        chosen = next((r for r in a9["rows"] if r["label"] == f"recall target {a9['recall_target']:.2f}"), None)
        if chosen:
            rows.append(("A9", f"alarm threshold {chosen['threshold']:.3f}", a9["winner"],
                         {**a9["winner_val"], "active_recall": chosen["val_recall"], "active_precision": chosen["val_precision"]},
                         {**a9["winner_test"], "active_recall": chosen["test_recall"], "active_precision": chosen["test_precision"]}))
    head = ["Study", "Carried forward", "Val Active recall", "Val Active precision", "Val mIoU", "Val macro Dice",
            "Val missed fire frames", "Δ val recall vs baseline", "Test Active recall", "Test mIoU", "Run"]
    lines = ["# Master comparison: the recall climb", "",
             "One row per study: what it carried forward and its validation scores (screening epochs). "
             f"Baseline = A1 RGB-only vanilla (val Active recall {fmt(base_val.get('active_recall'))}).", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    csv_rows = []
    for sid, text, run, val, test in rows:
        val, test = val or {}, test or {}
        d = delta(val.get("active_recall"), base_val.get("active_recall"))
        lines.append(f"| {sid} | {text} | {fmt(val.get('active_recall'))} | {fmt(val.get('active_precision'))} "
                     f"| {fmt(val.get('mIoU'))} | {fmt(val.get('macro_Dice'))} | {fmt(val.get('missed_fire_frames'))} "
                     f"| {'n/a' if d is None else f'{d:+.4f}'} | {fmt(test.get('active_recall'))} | {fmt(test.get('mIoU'))} | `{run}` |")
        csv_rows.append({"study": sid, "carried_forward": text, "run_name": run,
                         **{f"val_{k}": v for k, v in val.items()}, **{f"test_{k}": v for k, v in test.items()},
                         "delta_val_recall_vs_baseline": d})
    final = ladder.data.get("final")
    if final:
        lines += ["", f"## Final runs ({final['epochs']} epochs, test set)", "",
                  "| Site | Model | Test Active recall | Test Active precision | Test Active F1/Dice | Test mIoU "
                  "| Test missed fire frames | Active recall under smoke 0.6 | Active recall, thermal off "
                  "| Active recall with A9 threshold | Run |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in final["runs"]:
            t = r.get("test") or {}
            lines.append(f"| {r['split']} | {r['role']} | {fmt(t.get('active_recall'))} | {fmt(t.get('active_precision'))} "
                         f"| {fmt(t.get('active_F1'))} | {fmt(t.get('mIoU'))} | {fmt(t.get('missed_fire_frames'))} "
                         f"| {fmt((r.get('smoke_0.6') or {}).get('active_recall'))} "
                         f"| {fmt((r.get('thermal_off') or {}).get('active_recall'))} "
                         f"| {fmt((r.get('test_threshold') or {}).get('active_recall'))} | `{r['run_name']}` |")
            csv_rows.append({"study": "FINAL", "carried_forward": f"{r['split']} {r['role']}", "run_name": r["run_name"],
                             **{f"test_{k}": v for k, v in t.items()}})
    lines += ["", "Single runs (one seed). Validation rows choose; test rows are for reporting only."]
    (ladder.root / "MASTER_COMPARISON.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    study.write_csv(ladder.root / "MASTER_COMPARISON.csv", csv_rows)
    print(f"\nMaster table: {ladder.root / 'MASTER_COMPARISON.md'}")


# ----------------------------------------------------------------------------- command line
def parser(description=__doc__):
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("study", nargs="?", help="A1 ... A9, final, table (rewrite the master table) or list")
    p.add_argument("--config", default="local_config.json")
    p.add_argument("--split", default=None, help="site used to choose settings (default graminoid); "
                   "for 'final': the sites to report on (default both)")
    p.add_argument("--quick", action="store_true", help="run only a subset of the variants (checks the study runs)")
    p.add_argument("--allow-skip", action="store_true", help="start even if an earlier study is not finished")
    p.add_argument("--no-matching", action="store_true", help="A1: skip the XoFTR matching pairs")
    p.add_argument("--recall-target", type=float, default=None, help="A9: recall the threshold must reach (default 0.90)")
    p.add_argument("--study-split", default="graminoid", help="final: the site the studies used")
    return p


def list_studies():
    print("Ablation studies (run in order, one at a time):")
    for sid, spec in STUDIES.items():
        print(f"  {sid}  {spec['title']:<44} python ablations/run_study.py {sid}")
    print(f"  final {FINAL['title']:<43} python ablations/run_study.py final")


def main(argv=None, fixed=None):
    args = parser().parse_args(argv)
    sid = (fixed or args.study or "list")
    sid = sid.upper() if sid.lower() not in ("final", "list", "table") else sid.lower()
    if sid == "list":
        list_studies()
        return
    if sid not in STUDIES and sid not in ("final", "table"):
        raise SystemExit(f"Unknown study {sid!r}. Choose from: {', '.join(ORDER)}, final, table.")
    base = study.load_base(args)
    split = args.study_split if sid in ("final", "table") else (args.split or "graminoid")
    if sid != "final":
        study.split_list(split)
    ladder = Ladder(base, split)
    if sid == "table":
        write_master(ladder)
        return
    if sid == "final":
        args.split = args.split or "both"
        with progress.track(base["output_root"], "ablation_final", args.split) as t:
            run_final(ladder, args, t)
        return
    ladder.require(sid, args.allow_skip)
    folder = STUDIES[sid]["folder"]
    with progress.track(base["output_root"], f"ablation_{folder}", split, quick=args.quick) as t:
        if sid == "A1":
            study_a1(ladder, args, t)
        elif sid == "A9":
            study_a9(ladder, args, t)
        else:
            study_groups(ladder, sid, args, t)
    write_master(ladder)
    nxt = ORDER[ORDER.index(sid) + 1] if sid != ORDER[-1] else "final"
    print(f"\nNext: python ablations/run_study.py {nxt}" + (" --quick" if args.quick else ""))
