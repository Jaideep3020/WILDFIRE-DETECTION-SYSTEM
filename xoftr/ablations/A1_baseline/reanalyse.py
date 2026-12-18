"""Re-analyse the finished A1 runs under the new scoring rules, using ONLY the exported values (no training).

  python ablations/A1_baseline/reanalyse.py           # reads ablations/A1_baseline/results/, writes REANALYSIS.md there

What it answers from the data A1 already produced:
  1. pixel recall AND frame recall (was the fire noticed), validation and test;
  2. which epoch the new rule (validation Active recall, Active precision >= floor) would have kept, versus the
     best-mIoU epoch that was kept (validation, working grid; from history.csv);
  3. how noisy validation is: mean ± spread over the last epochs, a stand-in for seed-to-seed spread;
  4. a confidence interval on test, by resampling whole test clips (per_image.csv);
  5. how much recall a different alarm threshold would buy (precision-recall curves, active_pr.json).
What it cannot answer without training: the test score of the recall-chosen epoch (only the best-mIoU checkpoint
was saved), other seeds, and the other direction (Canopy held out).
"""
import argparse
import csv
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from wildfire.common import read_json, write_json
from wildfire.studies import aggregate, clear_difference, fmt, fmt_sd, signed, summary

ROLES = (("baseline", "RGB only"), ("multimodal", "RGB + thermal"))


def load(folder):
    rows = list(csv.DictReader((folder / "history.csv").open(encoding="utf-8")))
    history = [{k: (float(v) if v not in ("", None) else None) for k, v in r.items()} for r in rows]
    return {"history": history,
            "val": read_json(folder / "val_calibration" / "metrics.json"),
            "test": read_json(folder / "test" / "metrics.json"),
            "per_image_test": list(csv.DictReader((folder / "test" / "per_image.csv").open(encoding="utf-8"))),
            "pr_val": read_json(folder / "val_calibration" / "active_pr.json"),
            "pr_test": read_json(folder / "test" / "active_pr.json")}


def recall_rule(h, floor):
    """Same rule as wildfire.train.selection_score with select_metric 'active_recall'."""
    r, p = h["val_active_recall"], h["val_active_precision"] or 0.0
    return r if p >= floor else r - 1.0


def epoch_choice(history, floor):
    by_miou = max(history, key=lambda h: h["val_mIoU"])
    by_recall = max(history, key=lambda h: recall_rule(h, floor))
    return by_miou, by_recall


def epoch_band(history, last):
    """Mean ± spread of the validation scores over the last `last` epochs (a stand-in for seed spread)."""
    keys = ("val_active_recall", "val_active_precision", "val_mIoU", "val_smoldering_recall")
    return aggregate([{k: h[k] for k in keys} for h in history[-last:]])


def clip_bootstrap(per_image, column, resamples=2000, seed=0):
    """Mean of a per-image score with a 95% interval, resampling whole clips (images of a clip are not independent)."""
    clips = {}
    for row in per_image:
        if row.get(column) not in ("", None):
            clips.setdefault(row["clip"], []).append(float(row[column]))
    names = sorted(clips)
    if not names:
        return None
    point = sum(v for n in names for v in clips[n]) / sum(len(clips[n]) for n in names)
    rng, stats = random.Random(seed), []
    for _ in range(resamples):
        values = [v for n in (rng.choice(names) for _ in names) for v in clips[n]]
        stats.append(sum(values) / len(values))
    stats.sort()
    return {"mean": point, "low": stats[int(0.025 * resamples)], "high": stats[int(0.975 * resamples) - 1],
            "clips": len(names), "images": sum(len(clips[n]) for n in names)}


def pr_points(pr, floor):
    """Active pixel recall at the default 0.5 threshold, and the best recall whose precision stays >= floor."""
    t, p, r = pr["threshold"], pr["precision"], pr["recall"]
    at_half = min(range(len(t)), key=lambda i: abs(t[i] - 0.5))
    ok = [i for i in range(len(t)) if p[i] is not None and r[i] is not None and p[i] >= floor]
    best = max(ok, key=lambda i: r[i]) if ok else None
    return {"AP": pr.get("approximate_average_precision"),
            "recall_at_0.5": r[at_half], "precision_at_0.5": p[at_half],
            "best_recall": r[best] if best is not None else None,
            "precision_there": p[best] if best is not None else None,
            "threshold_there": t[best] if best is not None else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default=str(HERE / "results"), help="the exported A1 results folder")
    parser.add_argument("--min-precision", type=float, default=0.3, help="Active precision floor of the recall rule")
    parser.add_argument("--last-epochs", type=int, default=5, help="epochs used for the validation noise band")
    args = parser.parse_args()
    root = Path(args.results)
    runs = {role: load(root / role) for role, _ in ROLES}
    floor, last = args.min_precision, args.last_epochs
    out = {"min_precision": floor, "last_epochs": last}
    L = ["# A1 baseline: re-analysis under the new scoring rules", "",
         "Made from the exported A1 values only; nothing was retrained. Held out: Graminoid (train and validation on "
         "Canopy). One seed (42).", ""]

    # 1. pixel and frame recall
    L += ["## 1. Pixel recall and frame recall", "",
          "Pixel recall = share of Active-fire pixels found (how well the fire is outlined). Frame recall = share of "
          "images with Active fire in which an Active region was raised (was the fire noticed).", "",
          "| Run | Val pixel recall | Val frame recall | Val fire images missed | Test pixel recall | Test frame recall | Test fire images missed | Test frame false alarms |",
          "|---|---|---|---|---|---|---|---|"]
    out["recall"] = {}
    for role, label in ROLES:
        v, t = summary(runs[role]["val"]), summary(runs[role]["test"])
        fv, ft = runs[role]["val"]["frame_detection"]["active"], runs[role]["test"]["frame_detection"]["active"]
        out["recall"][role] = {"val": v, "test": t}
        L.append(f"| {label} | {fmt(v['active_recall'])} | {fmt(v['active_frame_recall'])} | {fv['FN']} of {fv['TP'] + fv['FN']} "
                 f"| {fmt(t['active_recall'])} | {fmt(t['active_frame_recall'])} | {ft['FN']} of {ft['TP'] + ft['FN']} | {ft['FP']} |")

    # 2. which epoch the recall rule would keep
    L += ["", "## 2. Which epoch the recall rule would keep", "",
          f"Rule: the best validation Active recall with Active precision at least {floor}. Validation here is on the "
          "working grid (history.csv), so values differ slightly from section 1.", "",
          "| Run | Kept (best mIoU): epoch | recall | precision | mIoU | Recall rule: epoch | recall | precision | mIoU | Recall gained |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    out["epoch_choice"] = {}
    for role, label in ROLES:
        a, b = epoch_choice(runs[role]["history"], floor)
        out["epoch_choice"][role] = {"kept_by_mIoU": a, "recall_rule": b}
        L.append(f"| {label} | {int(a['epoch'])} | {fmt(a['val_active_recall'])} | {fmt(a['val_active_precision'])} | "
                 f"{fmt(a['val_mIoU'])} | {int(b['epoch'])} | {fmt(b['val_active_recall'])} | "
                 f"{fmt(b['val_active_precision'])} | {fmt(b['val_mIoU'])} | "
                 f"{signed(b['val_active_recall'] - a['val_active_recall'])} |")
    L += ["", "The recall-rule epoch was not saved as a checkpoint, so its test score is unknown without retraining."]

    # 3. noise band
    L += ["", f"## 3. How noisy is validation? (last {last} epochs)", "",
          "Mean ± spread of the validation scores over the last epochs, when the learning rate is already small. It "
          "stands in for seed-to-seed spread, which needs extra runs to measure.", "",
          "| Run | Val Active recall | Val Active precision | Val mIoU | Val Smoldering recall |", "|---|---|---|---|---|"]
    bands = {}
    for role, label in ROLES:
        m, s = epoch_band(runs[role]["history"], last)
        bands[role] = (m, s)
        L.append(f"| {label} | {fmt_sd(m['val_active_recall'], s['val_active_recall'])} | "
                 f"{fmt_sd(m['val_active_precision'], s['val_active_precision'])} | {fmt_sd(m['val_mIoU'], s['val_mIoU'])} | "
                 f"{fmt_sd(m['val_smoldering_recall'], s['val_smoldering_recall'])} |")
    (bm, bs), (mm, ms) = bands["baseline"], bands["multimodal"]
    verdicts = {k: clear_difference(mm[k], ms[k], bm[k], bs[k]) for k in bm}
    out["noise_band"] = {"baseline": bm, "baseline_sd": bs, "multimodal": mm, "multimodal_sd": ms, "beyond_spread": verdicts}
    L += ["", "RGB + thermal minus RGB only, and whether the gap is larger than the two spreads added together:", "",
          "| Score | Difference | Beyond the spread? |", "|---|---|---|"]
    for k, name in (("val_active_recall", "Val Active recall"), ("val_active_precision", "Val Active precision"),
                    ("val_mIoU", "Val mIoU"), ("val_smoldering_recall", "Val Smoldering recall")):
        L.append(f"| {name} | {signed(mm[k] - bm[k])} | {verdicts[k]} |")

    # 4. test confidence interval
    L += ["", "## 4. Test confidence intervals (resampling whole test clips)", "",
          "Mean per-image score with a 95% interval from 2,000 resamples of the test clips. Per-image means weight "
          "every image equally, so they differ from the pixel-pooled scores above. Per-image recall is not stored, so "
          "Active IoU is used.", "",
          "| Run | Clips / images | Mean Active IoU [95% interval] | Mean mIoU [95% interval] |", "|---|---|---|---|"]
    out["test_interval"] = {}
    for role, label in ROLES:
        a = clip_bootstrap(runs[role]["per_image_test"], "active_IoU")
        m = clip_bootstrap(runs[role]["per_image_test"], "mIoU")
        out["test_interval"][role] = {"active_IoU": a, "mIoU": m}
        L.append(f"| {label} | {a['clips']} / {a['images']} | {fmt(a['mean'])} [{fmt(a['low'])}, {fmt(a['high'])}] | "
                 f"{fmt(m['mean'])} [{fmt(m['low'])}, {fmt(m['high'])}] |")
    ia, ib = out["test_interval"]["baseline"]["active_IoU"], out["test_interval"]["multimodal"]["active_IoU"]
    overlap = not (ia["high"] < ib["low"] or ib["high"] < ia["low"])
    L += ["", f"The two Active IoU intervals {'overlap' if overlap else 'do not overlap'}: the test difference between "
          f"the models is {'within' if overlap else 'beyond'} clip-to-clip variation."]

    # 5. threshold
    L += ["", "## 5. Recall available from the alarm threshold alone (no retraining)", "",
          f"From the Active precision-recall curves: pixel recall at the default threshold 0.5, and the highest recall "
          f"whose precision stays at least {floor}.", "",
          "| Run | Set | AP | Recall at 0.5 | Precision at 0.5 | Best recall (precision ≥ floor) | Its precision | Its threshold |",
          "|---|---|---|---|---|---|---|---|"]
    out["threshold"] = {}
    for role, label in ROLES:
        for part, name in (("pr_val", "val"), ("pr_test", "test")):
            q = pr_points(runs[role][part], floor)
            out["threshold"].setdefault(role, {})[name] = q
            L.append(f"| {label} | {name} | {fmt(q['AP'])} | {fmt(q['recall_at_0.5'])} | {fmt(q['precision_at_0.5'])} | "
                     f"{fmt(q['best_recall'])} | {fmt(q['precision_there'])} | {fmt(q['threshold_there'])} |")
    L += ["", "Only the validation rows may be used to choose a threshold; the test rows show what that choice would "
          "cost or gain on the held-out site."]

    L += ["", "## What still needs training", "",
          "- The test score of the epoch the recall rule picks (only the best-mIoU checkpoint was saved).",
          "- Real seed-to-seed spread (section 3 is an estimate from one run).",
          "- The other direction: Canopy held out, trained on Graminoid."]
    (root / "REANALYSIS.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    write_json(root / "reanalysis.json", out)
    print(f"Wrote {root / 'REANALYSIS.md'} and {root / 'reanalysis.json'}")


if __name__ == "__main__":
    main()
