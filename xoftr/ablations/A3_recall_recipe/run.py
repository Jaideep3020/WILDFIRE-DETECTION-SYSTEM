"""A3 - Recall recipe (recall plan, Phase 1): does a stronger RGB training recipe raise Active-fire recall?

  python ablations/A3_recall_recipe/run.py --quick       # 1 training epoch of the recipe only: checks it runs (~6 min)
  python ablations/A3_recall_recipe/run.py               # A2 RGB reference (reused) + the recipe (30 epochs, ~3-4 h)
  python ablations/A3_recall_recipe/run.py --seeds 42 43 44

Settings (a3_settings.py): the A2 RGB reference, unchanged (its finished run is reused, not retrained), and the
recipe = class-weighted cross-entropy + focal-Tversky on Active, scale augmentation 0.4-1.4, 30 epochs, weight EMA.
Each is scored on clean validation/test and under the A2 test smoke (0.6, 0.8, and 0.8 at dusk), plus validation smoke
0.8. Verdict (validation only): the recipe helps if clean AND smoke-0.8 validation Active recall both rise by more than
NOISE with precision >= MIN_PRECISION. Test numbers, including recall at the calibrated alarm threshold, are reported.
Writes <results>/studies/<split>/A3_recall_recipe/comparison_table.md and VERDICT.md.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
import a3_settings as A3
from wildfire import study, studies
from wildfire.common import read_json, run_dir

STUDY_ID, FOLDER, TITLE = "A3", "A3_recall_recipe", "Recall recipe for RGB (recall plan, Phase 1)"
COLUMNS = [("val", "active_recall", "Val clean Active recall"),
           ("val", "active_precision", "Val clean Active precision"),
           ("val", "mIoU", "Val mIoU"),
           ("val_smoke_0.8", "active_recall", "Val smoke 0.8 Active recall"),
           ("val_smoke_0.8", "active_precision", "Val smoke 0.8 Active precision"),
           ("test", "active_recall", "Test clean recall"),
           ("test", "active_precision", "Test clean precision"),
           ("test", "active_op_recall", "Test clean recall at alarm threshold"),
           ("test", "active_op_precision", "Test clean precision at alarm threshold"),
           ("test", "active_frame_recall", "Test clean frame recall"),
           ("test", "mIoU", "Test mIoU"),
           ("test_smoke_0.6", "active_recall", "Test smoke 0.6 recall"),
           ("test_smoke_0.8", "active_recall", "Test smoke 0.8 recall"),
           ("test_smoke_0.8", "active_op_recall", "Test smoke 0.8 recall at alarm threshold"),
           ("test_dark_smoke_0.8", "active_recall", "Test smoke 0.8 at dusk recall")]


def get(entry, part, key="active_recall"):
    return (entry.get(part) or {}).get(key)


def verdict(ref, cand):
    """Validation-only decision: both focus recalls up by more than NOISE, precision above the floor."""
    lines, ok = [], True
    for part, key in A3.FOCUS:
        a, b = get(cand, part, key), get(ref, part, key)
        p = get(cand, part, "active_precision")
        gain = None if a is None or b is None else a - b
        good = gain is not None and gain > A3.NOISE and (p or 0) >= A3.MIN_PRECISION
        ok &= good
        lines.append(f"| {part} {key} | {b:.4f} | {a:.4f} | {gain:+.4f} | {p or 0:.4f} | {'yes' if good else 'no'} |"
                     if gain is not None else f"| {part} {key} | n/a | n/a | n/a | n/a | no |")
    return ok, lines


def quick(base, split):
    cfg = studies.configure(base, A3.RECIPE, split, 1)
    print(f"[A3 quick] {cfg['run_name']}: 1 epoch of the recipe")
    study.run_experiment(cfg, stage="train")
    done = run_dir(cfg) / "train_done.json"
    if not done.exists():
        raise SystemExit("The recipe did not finish one epoch; see the log above")
    print(read_json(run_dir(cfg) / "history.json"))
    print("Quick check passed: the recipe trains and validates (EMA weights in best.pt).")


def run_split(base, split, seeds):
    record = studies.StudyRecord(base, split)
    folder = record.folder(FOLDER)
    runs = {}
    for name, group, label, overrides, epochs in A3.SETTINGS:
        entry = studies.run_seeds(base, overrides, split, epochs, seeds, A3.CONDITIONS)
        entry.update(name=name, group=group, label=label, overrides=overrides, epochs=epochs)
        runs[name] = entry
    ref, cand = runs["rgb_ref"], runs["recipe"]
    helps, lines = verdict(ref, cand)
    rows = []
    for r in runs.values():
        parts = {p: r.get(p) for p, _, _ in COLUMNS} | {p + "_sd": r.get(p + "_sd") for p, _, _ in COLUMNS}
        rows.append({"group": r["group"], "change": r["label"], "run_names": r["run_names"], "seeds": r["seeds"],
                     **parts, "d_baseline": studies.delta(get(r, "val"), get(ref, "val")),
                     "clear": "n/a" if r is ref else studies.clear_difference(
                         get(r, "val"), get(r, "val_sd"), get(ref, "val"), get(ref, "val_sd")),
                     "status": "failed" if not r["ok"] else r["group"]})
    intro = [f"Held-out (test) site: **{split.capitalize()}**; training and validation on the other site.", "",
             "**Question:** does a stronger RGB recipe (class-weighted CE + focal-Tversky on Active, scale 0.4-1.4, "
             "30 epochs, weight EMA) raise Active-fire recall over A2's RGB reference? Validation decides; test is "
             f"reported. Seeds {', '.join(map(str, seeds))}."]
    studies.write_table(folder, f"{STUDY_ID} - {TITLE} (held out: {split})", intro, rows, columns=COLUMNS,
                        delta_label="Δ val clean recall vs reference")
    text = [f"# A3 verdict ({split})", "",
            f"The recipe helps if clean and smoke-0.8 validation Active recall both rise by more than {A3.NOISE} with "
            f"precision >= {A3.MIN_PRECISION}.", "",
            "| Validation metric | Reference | Recipe | Gain | Recipe precision | Passes |", "|---|---|---|---|---|---|",
            *lines, "", f"**{'HELPS' if helps else 'DOES NOT HELP (yet)'}**", "",
            "Test (reported only): clean recall "
            f"{get(ref, 'test') or 0:.4f} -> {get(cand, 'test') or 0:.4f}; at the alarm threshold "
            f"{get(ref, 'test', 'active_op_recall') or 0:.4f} -> {get(cand, 'test', 'active_op_recall') or 0:.4f}; "
            f"smoke 0.8 {get(ref, 'test_smoke_0.8') or 0:.4f} -> {get(cand, 'test_smoke_0.8') or 0:.4f}."]
    (folder / "VERDICT.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    record.data["studies"][STUDY_ID] = {"title": TITLE, "runs": list(runs.values()), "seeds": seeds,
                                        "helps": helps, "done": all(r["ok"] for r in runs.values())}
    record.save()
    print("\n".join(text))
    return record.data["studies"][STUDY_ID]["done"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="local_config.json")
    parser.add_argument("--split", default="graminoid", help="held-out site: graminoid, canopy or both")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--quick", action="store_true", help="train the recipe for 1 epoch only (a run check)")
    args = parser.parse_args()
    base = study.load_base(args)
    if args.quick:
        quick(base, study.split_list(args.split)[0])
        return
    seeds = args.seeds or [int(s) for s in base["studies"]["seeds"]]
    failed = [s for s in study.split_list(args.split) if not run_split(base, s, seeds)]
    if failed:
        raise SystemExit(f"A3 did not finish for {', '.join(failed)} (see ablation_errors.csv)")


if __name__ == "__main__":
    main()
