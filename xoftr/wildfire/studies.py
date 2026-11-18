"""Shared helpers for the ablation studies in ablations/ (one folder per study).

Holds only what the studies have in common:
  - VANILLA / BASELINE_RGB: the plain starting settings (no special techniques);
  - configure(): config + a run name that is identical whenever the training settings are identical,
    so a setting reached again in a later study is reused, not retrained;
  - summary() / run(): train + evaluate one setting and read back the numbers every table shows;
  - StudyRecord: what each study ran and carried forward (<results>/studies/studies_state.json);
  - write_table(): the comparison table each study writes.

Focus metric: Active-fire RECALL (a missed fire is the dangerous error), always shown next to Active
precision, mIoU and Dice so a recall gain bought with false alarms is visible. Choices use VALIDATION
scores; test scores are reported only.
"""
from __future__ import annotations

from pathlib import Path

from . import study
from .common import digest, normalize_config, read_json, run_dir, write_json

# ----------------------------------------------------------------------------- starting settings
VANILLA = {                                   # "no special techniques"
    "model.name": "early",                    # plain RGB + thermal stacked at the input
    "model.backbone": "mit_b0",
    "registration.method": "provided",        # the dataset's own homography
    "data.thermal_repr": "color",
    "data.fire_crop_probability": 0.0,        # random crops only
    "data.flip": True,                        # flips are the only augmentation
    "training.class_weights": False,          # plain, unweighted cross-entropy ...
    "training.dice_weight": 0.0,              # ... with no Dice term
    "training.thermal_dropout": 0.0,
    "training.rgb_corruption_probability": 0.0,
}
BASELINE_RGB = {**VANILLA, "model.name": "rgb"}   # every "Δ vs baseline" is measured against this


def configure(base, overrides, split, epochs):
    """Config for one study run. The name ends in a digest of every training-relevant setting."""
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
    cfg["run_name"] = "_".join(["S", split, cfg["model"]["name"], reg, cfg["model"]["backbone"].replace("mit_", ""),
                                cfg["data"]["thermal_repr"], f"e{epochs}", digest(key)[:8]])
    return cfg


# ----------------------------------------------------------------------------- metrics
def metrics_file(cfg, label):
    path = run_dir(cfg) / "evaluation" / label / "metrics.json"
    return read_json(path) if path.exists() else None


def summary(metrics):
    """The numbers every comparison table shows, from one evaluation metrics.json."""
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


def run(cfg):
    """Train (if needed) and evaluate one setting on validation and test; returns its numbers."""
    score = study.run_experiment(cfg, stage="all")
    val = summary(metrics_file(cfg, "val_calibration"))   # written by the validation pass of the evaluate stage
    return {"run_name": cfg["run_name"], "ok": score is not None and val is not None,
            "val": val, "test": summary(metrics_file(cfg, "test"))}


def short(entry):
    v = entry.get("val") or {}
    return f"val Active recall {v.get('active_recall')}, mIoU {v.get('mIoU')}" if entry["ok"] else "failed"


def delta(a, b):
    return None if a is None or b is None else a - b


# ----------------------------------------------------------------------------- what each study did
class StudyRecord:
    """<results>/studies/studies_state.json: per study, what ran and which setting it carries forward."""

    def __init__(self, base, split):
        self.base, self.split = base, split
        self.root = Path(base["output_root"]) / "studies"
        self.path = self.root / "studies_state.json"
        self.data = read_json(self.path) if self.path.exists() else {}
        if self.data and self.data.get("split") != split:
            raise SystemExit(f"The studies so far used split {self.data.get('split')!r}, not {split!r}. "
                             "Use the same --split for every study (default graminoid).")
        self.data.setdefault("split", split)
        self.data.setdefault("studies", {})

    def save(self):
        write_json(self.path, self.data)

    def epochs(self):
        return int(self.base["studies"]["epochs"])

    def folder(self, name):
        path = self.root / name
        path.mkdir(parents=True, exist_ok=True)
        return path

    def require(self, study_id, hint):
        if not self.data["studies"].get(study_id, {}).get("done"):
            raise SystemExit(f"Study {study_id} has not finished yet. Run first:  {hint}")

    def baseline_val(self):
        a1 = self.data["studies"].get("A1", {})
        rgb = next((c for c in a1.get("runs", []) if c.get("role") == "baseline"), None)
        return (rgb or {}).get("val")


# ----------------------------------------------------------------------------- comparison tables
COLUMNS = [("val", "active_recall", "Val Active recall"), ("val", "active_precision", "Val Active precision"),
           ("val", "active_F1", "Val Active F1/Dice"), ("val", "active_IoU", "Val Active IoU"),
           ("val", "smoldering_recall", "Val Smoldering recall"), ("val", "mIoU", "Val mIoU"),
           ("val", "macro_Dice", "Val macro Dice"), ("val", "missed_fire_frames", "Val missed fire frames"),
           ("test", "active_recall", "Test Active recall"), ("test", "active_precision", "Test Active precision"),
           ("test", "mIoU", "Test mIoU"), ("test", "missed_fire_frames", "Test missed fire frames")]


def fmt(value):
    return "n/a" if value is None else f"{value:.4f}"


def signed(value):
    return "n/a" if value is None else f"{value:+.4f}"


def write_table(folder, title, intro, rows):
    """rows: dicts with group, change, run_name, val, test, d_baseline, status."""
    head = ["Group", "What changed", *[c[2] for c in COLUMNS], "Δ val recall vs baseline", "Status", "Run"]
    lines = [f"# {title}", "", *intro, "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    csv_rows = []
    for r in rows:
        values = [(r.get(part) or {}).get(key) for part, key, _ in COLUMNS]
        lines.append("| " + " | ".join([r["group"], r["change"], *[fmt(v) for v in values], signed(r.get("d_baseline")),
                                       r["status"], f"`{r['run_name']}`"]) + " |")
        csv_rows.append({"group": r["group"], "change": r["change"],
                         **{label: v for (_, _, label), v in zip(COLUMNS, values)},
                         "delta_val_recall_vs_baseline": r.get("d_baseline"), "status": r["status"],
                         "run_name": r["run_name"]})
    lines += ["", "Validation scores are used for choices; test scores are for information only. Single runs (one seed): "
              "differences below about 0.01 may be noise. 'Missed fire frames' = share of images containing Active "
              "fire in which no Active region was raised."]
    (Path(folder) / "comparison_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    study.write_csv(Path(folder) / "comparison_table.csv", csv_rows)
    print(f"\nComparison table: {Path(folder) / 'comparison_table.md'}")
