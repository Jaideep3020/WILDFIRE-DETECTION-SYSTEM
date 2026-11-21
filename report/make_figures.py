"""Build every figure and the numbers file of the IEEE report from the saved result files (no training, no GPU).

  python report/make_figures.py            # from the repository root; writes report/figures/* and report/numbers.json

Reads <results> = workspace/results (run folders, evaluation/*/metrics.json, history.json, active_pr.json,
phase0/<run>/phase0.json) and the HotSight records prepared by xoftr/wildfire/study.py (class counts only).
Every number printed in the paper comes from report/numbers.json, which this script writes.
"""
import json
import os
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "workspace" / "results"
OUT = ROOT / "report" / "figures"
CLASSES = ["Active", "Smoldering", "Warm", "Background", "Unknown"]
RGB2, PROP = "A2 RGB (CLAHE, smoke aug.)", "A2 Proposed (XoFTR + gated CMX)"
RUNS = {
    "A1 RGB": "S_graminoid_rgb_provided_b0_color_e15_af90e9c8",
    "A1 RGB+T (early)": "S_graminoid_early_provided_b0_color_e15_0bca7d1b",
    RGB2: "S_graminoid_rgb_xoftr_pooled_b0_color_e15_s42_37e5d201",
    PROP: "S_graminoid_cmx_vis_xoftr_pooled_b0_color_e15_s42_0aa85f76",
}
COLOURS = {"A1 RGB": "#9aa5b1", "A1 RGB+T (early)": "#c9a227", RGB2: "#1f6fb2", PROP: "#d1495b"}
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 200, "savefig.bbox": "tight", "legend.frameon": False})


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def metrics(run, cond):
    p = RESULTS / RUNS[run] / "evaluation" / cond / "metrics.json"
    return load(p) if p.exists() else None


def active(m, region="full_rgb"):
    return m[region]["per_class"]["active"]


def class_distribution(numbers):
    """Pixel share of each class per split, from the dataset records (exact counts)."""
    sys.path.insert(0, str(ROOT / "xoftr"))
    os.chdir(ROOT / "xoftr")   # config paths are relative to xoftr/
    from wildfire import study
    records = study.prepare(load(RESULTS / RUNS[RGB2] / "config.json"))
    shares, frames = {}, {}
    for split in ("train", "val", "test"):
        c = np.sum([r["class_counts"] for r in records if r["split"] == split], axis=0).astype(float)
        shares[split] = (c / c.sum()).tolist()
        frames[split] = sum(r["split"] == split for r in records)
    numbers["class_share"], numbers["frames"] = shares, frames
    fig, ax = plt.subplots(figsize=(3.4, 1.7))
    x = np.arange(5)
    for i, (split, label) in enumerate([("train", "Canopy train"), ("val", "Canopy val"), ("test", "Graminoid test")]):
        ax.bar(x + (i - 1) * 0.27, np.array(shares[split]) * 100, 0.27, label=f"{label} ({frames[split]} frames)",
               color=["#1f6fb2", "#8fb8de", "#d1495b"][i])
    ax.set_xticks(x, ["Active", "Smold.", "Warm", "Backgr.", "Unknown"])
    ax.set_ylabel("Pixels (%, log scale)")
    ax.set_yscale("log")
    ax.legend(fontsize=6, loc="upper left")
    fig.savefig(OUT / "class_distribution.pdf")
    plt.close(fig)


def training_curves(numbers):
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.55), sharex=True)
    for run in RUNS:
        h = load(RESULTS / RUNS[run] / "history.json")
        e = [r["epoch"] for r in h]
        axes[0].plot(e, [r["val_active_recall"] for r in h], color=COLOURS[run], lw=1, label=run)
        axes[1].plot(e, [r["train_loss"] for r in h], color=COLOURS[run], lw=1)
        # A1 runs predate the best_epoch field; they were selected on validation mIoU
        best = load(RESULTS / RUNS[run] / "train_done.json").get("best_epoch") or \
            max(h, key=lambda r: r["val_mIoU"])["epoch"]
        numbers.setdefault("best_epoch", {})[run] = best
        numbers.setdefault("history", {})[run] = [{k: r.get(k) for k in ("epoch", "train_loss", "val_mIoU",
                                                  "val_active_recall", "val_active_precision")} for r in h]
    axes[0].set_ylabel("Val Active recall")
    axes[1].set_ylabel("Training loss")
    for a in axes:
        a.set_xlabel("Epoch")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=5.5,
               bbox_to_anchor=(0.5, -0.22))
    fig.tight_layout()
    fig.savefig(OUT / "training_curves.pdf")
    plt.close(fig)


def confusion(numbers):
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.75))
    short = ["Act", "Smo", "Warm", "Bg", "Unk"]
    for ax, run in zip(axes, [RGB2, PROP]):
        cm = np.loadtxt(RESULTS / RUNS[run] / "evaluation" / "test" / "confusion_matrix.csv", delimiter=",")
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        numbers.setdefault("confusion_test_rownorm", {})[run] = norm.round(4).tolist()
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=5.5,
                        color="white" if norm[i, j] > 0.5 else "black")
        ax.set_xticks(range(5), short, fontsize=6)
        ax.set_yticks(range(5), short, fontsize=6)
        ax.set_title("RGB (A2)" if run == RGB2 else "Proposed fusion (A2)", fontsize=7)
        ax.set_xlabel("Predicted", fontsize=6.5)
    axes[0].set_ylabel("True", fontsize=6.5)
    fig.tight_layout()
    fig.savefig(OUT / "confusion_test.pdf")
    plt.close(fig)


def pr_curves(numbers):
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    names = {"val_calibration": "val", "test": "test", "test_smoke_0.8": "test, smoke 0.8"}
    for run in [RGB2, PROP]:
        for cond, style in [("val_calibration", "--"), ("test", "-"), ("test_smoke_0.8", ":")]:
            p = RESULTS / RUNS[run] / "evaluation" / cond / "active_pr.json"
            if not p.exists():
                continue
            c = load(p)
            ax.plot(c["recall"], c["precision"], style, color=COLOURS[run], lw=1,
                    label=f"{'RGB' if run == RGB2 else 'Proposed'}, {names[cond]} "
                          f"(AP {c['approximate_average_precision']:.2f})")
            numbers.setdefault("AP", {}).setdefault(run, {})[cond] = c["approximate_average_precision"]
    ax.axhline(0.3, color="grey", lw=0.5)
    ax.set_xlabel("Active recall")
    ax.set_ylabel("Active precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=5.5, loc="upper right")
    fig.savefig(OUT / "pr_curves.pdf")
    plt.close(fig)


def smoke_curve(numbers):
    fig, ax = plt.subplots(figsize=(3.4, 1.6))
    for run, levels, style in [(RGB2, (0.4, 0.6, 0.8, 1.0), "o-"), (PROP, (0.4, 0.6, 0.8, 1.0), "o-"),
                               ("A1 RGB", (0.6, 0.8), "s--"), ("A1 RGB+T (early)", (0.6, 0.8), "s--")]:
        xs, ys = [0.0], [active(metrics(run, "test"))["recall"]]
        for s in levels:
            m = metrics(run, f"test_smoke_{s:g}")
            if m:
                xs.append(s)
                ys.append(active(m)["recall"])
        ax.plot(xs, ys, style, ms=2.5, lw=1, color=COLOURS[run], label=run)
        numbers.setdefault("smoke_curve", {})[run] = dict(zip([f"{x:g}" for x in xs], ys))
    ax.set_xlabel("Synthetic smoke severity on the test RGB image")
    ax.set_ylabel("Test Active recall")
    ax.set_ylim(0, 0.45)
    ax.legend(fontsize=5.5, loc="lower left")
    fig.savefig(OUT / "smoke_curve.pdf")
    plt.close(fig)


def tables(numbers):
    """Result rows from the official evaluation files (argmax and the calibrated operating point)."""
    rows = {}
    for run in RUNS:
        r = {}
        for cond in ("val_calibration", "val_smoke_0.8", "test", "test_smoke_0.6", "test_smoke_0.8",
                     "test_thermal_off_1", "test_thermal_shift_20", "test_dark_smoke_0.8"):
            m = metrics(run, cond)
            if not m:
                continue
            a = active(m)
            smo = m["full_rgb"]["per_class"]["smoldering"]
            r[cond] = {"recall": a["recall"], "precision": a["precision"], "IoU": a["IoU"], "F1": a["F1"],
                       "smoldering_recall": smo["recall"], "smoldering_IoU": smo["IoU"],
                       "mIoU": m["full_rgb"]["mIoU"], "macro_F1": m["full_rgb"]["macro_F1"],
                       "pixel_accuracy": m["full_rgb"].get("pixel_accuracy"),
                       "frame_recall": m["frame_detection"]["active"]["recall"],
                       "op_recall": (m.get("operating_point") or {}).get("active", {}).get("recall"),
                       "op_precision": (m.get("operating_point") or {}).get("active", {}).get("precision"),
                       "threshold": (m.get("alarm_thresholds") or {}).get("active"),
                       "threshold_source": m.get("threshold_source"),
                       "seconds_per_frame": m["segmentation_seconds_per_frame"],
                       "smoke_map_IoU": (m.get("visibility_estimation") or {}).get("smoke_IoU_at_0.3")}
        rows[run] = r
    numbers["rows"] = rows
    gate = RESULTS / RUNS[PROP] / "gate_test" / "gate_test.json"
    if gate.exists():
        g = load(gate)
        numbers["gate_test"] = {k: {c: v[c] for c in ("recall", "precision", "AP", "variant", "split", "corruption",
                                                      "best_recall_at_precision_0.3")}
                                for k, v in g["results"].items()}
        numbers["gate_stats"] = g["gate_stats"]
    for run in (RGB2, PROP):
        p = RESULTS / "phase0" / RUNS[run] / "phase0.json"
        if p.exists():
            numbers.setdefault("phase0", {})[run] = load(p)


def per_clip(numbers):
    p0 = numbers.get("phase0", {})
    if RGB2 not in p0:
        return
    clips = p0[RGB2]["test/base"]["clip"]
    order = sorted(clips, key=lambda c: -clips[c]["active_pixels"])
    total = sum(clips[c]["active_pixels"] for c in order)
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(3.4, 1.7))
    for r, off in [(RGB2, -0.2), (PROP, 0.2)]:
        if r in p0:
            cl = p0[r]["test/base"]["clip"]
            ax.bar(x + off, [cl[c]["recall_argmax"] or 0 for c in order], 0.4, color=COLOURS[r],
                   label="RGB (A2)" if r == RGB2 else "Proposed (A2)")
    ax2 = ax.twinx()
    ax2.plot(x, [clips[c]["active_pixels"] / total * 100 for c in order], "k.", ms=3)
    ax2.set_ylabel("Share of test Active px (%), dots", fontsize=6)
    ax.set_xticks(x, [c.replace("Graminoid-", "G") for c in order], fontsize=5.5, rotation=90)
    ax.set_ylabel("Active recall (argmax)")
    ax.legend(fontsize=5.5, loc="upper right")
    fig.savefig(OUT / "per_clip.pdf")
    plt.close(fig)


def copy_images():
    src = RESULTS / "matching_pairs" / "e99b3a19d6d5485f" / "Canopy__Canopy-08__f17400" / "matches.jpg"
    if src.exists():
        shutil.copy(src, OUT / "xoftr_matches.jpg")
    maps = RESULTS / "phase0" / RUNS[RGB2] / "maps" / "Graminoid-10"
    if maps.exists():
        files = sorted(maps.glob("*.png"))
        if files:
            shutil.copy(files[len(files) // 2], OUT / "graminoid10_maps.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    numbers = {}
    tables(numbers)
    training_curves(numbers)
    confusion(numbers)
    pr_curves(numbers)
    smoke_curve(numbers)
    per_clip(numbers)
    copy_images()
    class_distribution(numbers)   # last: it changes the working directory
    (ROOT / "report" / "numbers.json").write_text(json.dumps(numbers, indent=1, default=float), encoding="utf-8")
    print("figures:", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
