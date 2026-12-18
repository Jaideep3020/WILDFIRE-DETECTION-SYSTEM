"""A4 - Phase 2 fusion (recall plan, Phase 2): does a fixed thermal fusion add Active-fire recall to the RGB recipe?

  python ablations/A4_phase2_fusion/run.py --quick      # 1 training epoch of the fusion model: checks it runs (~10 min)
  python ablations/A4_phase2_fusion/run.py --screen     # 4-epoch screen: kappa, val recall, no comparison (~45 min)
  python ablations/A4_phase2_fusion/run.py              # A3 recipe (reused) + fusion, 30 epochs, full comparison

Settings (a4_settings.py): reference = A3's recall recipe (RGB only, finished run reused); candidate = the same recipe
with visibility-gated CMX fusion, heat thermal, modality dropout, a thermal auxiliary loss, no thermal leak outside
its view and a gate that can use the smoke map. Verdict (validation only): FUSION HELPS if validation smoke-0.8 Active
recall rises by more than NOISE (precision >= MIN_PRECISION) and clean validation recall is not lower by more than
NOISE. Test numbers are reported. Writes <results>/studies/<split>/A4_phase2_fusion/comparison_table.md and VERDICT.md.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
import a4_settings as A4
from wildfire import study, studies
from wildfire.common import read_json, run_dir

STUDY_ID, FOLDER, TITLE = "A4", "A4_phase2_fusion", "Phase 2 fusion on the recall recipe"
COLUMNS = [("val", "active_recall", "Val clean Active recall"),
           ("val", "active_precision", "Val clean Active precision"),
           ("val", "mIoU", "Val mIoU"),
           ("val_smoke_0.8", "active_recall", "Val smoke 0.8 Active recall"),
           ("val_smoke_0.8", "active_precision", "Val smoke 0.8 Active precision"),
           ("test", "active_recall", "Test clean recall"),
           ("test", "active_precision", "Test clean precision"),
           ("test", "active_op_recall", "Test clean recall at alarm threshold"),
           ("test", "active_op_precision", "Test clean precision at alarm threshold"),
           ("test", "mIoU", "Test mIoU"),
           ("test_smoke_0.6", "active_recall", "Test smoke 0.6 recall"),
           ("test_smoke_0.8", "active_recall", "Test smoke 0.8 recall"),
           ("test_smoke_0.8", "active_op_recall", "Test smoke 0.8 recall at alarm threshold"),
           ("test_dark_smoke_0.8", "active_recall", "Test smoke 0.8 at dusk recall"),
           ("test_thermal_off_1", "active_recall", "Test thermal off recall")]


def get(entry, part, key="active_recall"):
    return (entry.get(part) or {}).get(key)


def verdict(ref, cand):
    rows = []
    smoke, clean = get(cand, "val_smoke_0.8"), get(cand, "val")
    smoke_ref, clean_ref = get(ref, "val_smoke_0.8"), get(ref, "val")
    if None in (smoke, clean, smoke_ref, clean_ref):
        return False, ["| (missing results) | n/a | n/a | n/a | n/a | no |"]
    p = get(cand, "val_smoke_0.8", "active_precision") or 0
    smoke_ok = smoke - smoke_ref > A4.NOISE and p >= A4.MIN_PRECISION
    clean_ok = clean - clean_ref >= -A4.NOISE
    rows.append(f"| val smoke 0.8 Active recall (must rise > {A4.NOISE}) | {smoke_ref:.4f} | {smoke:.4f} | "
                f"{smoke - smoke_ref:+.4f} | {p:.4f} | {'yes' if smoke_ok else 'no'} |")
    rows.append(f"| val clean Active recall (may not fall > {A4.NOISE}) | {clean_ref:.4f} | {clean:.4f} | "
                f"{clean - clean_ref:+.4f} | {get(cand, 'val', 'active_precision') or 0:.4f} | "
                f"{'yes' if clean_ok else 'no'} |")
    return smoke_ok and clean_ok, rows


def short(base, split, epochs, label):
    cfg = studies.configure(base, A4.FUSION, split, epochs)
    print(f"[A4 {label}] {cfg['run_name']}: {epochs} epoch(s) of the fusion model")
    study.run_experiment(cfg, stage="train")
    if not (run_dir(cfg) / "train_done.json").exists():
        raise SystemExit("The fusion model did not finish training; see the log above")
    history = read_json(run_dir(cfg) / "history.json")
    for row in history:
        kappas = " ".join(f"{row[k]:.2f}" for k in sorted(row) if k.startswith("gate_kappa_"))
        print(f"epoch {row['epoch']}: val Active recall {row['val_active_recall'] or 0:.4f}, precision "
              f"{row['val_active_precision'] or 0:.4f}, mIoU {row['val_mIoU']:.4f}, thermal aux loss "
              f"{row.get('train_thermal_aux_loss') or 0:.4f}, kappa per stage {kappas}")
    print(f"{label} finished: {run_dir(cfg)}")


def run_split(base, split, seeds):
    record = studies.StudyRecord(base, split)
    folder = record.folder(FOLDER)
    runs = {}
    for name, group, label, overrides, epochs in A4.SETTINGS:
        conditions = A4.CONDITIONS if name == "fusion" else [c for c in A4.CONDITIONS if c[1] != "thermal_off"]
        entry = studies.run_seeds(base, overrides, split, epochs, seeds, conditions)
        entry.update(name=name, group=group, label=label, overrides=overrides, epochs=epochs)
        runs[name] = entry
    ref, cand = runs["recipe"], runs["fusion"]
    helps, lines = verdict(ref, cand)
    rows = []
    for r in runs.values():
        parts = {p: r.get(p) for p, _, _ in COLUMNS} | {p + "_sd": r.get(p + "_sd") for p, _, _ in COLUMNS}
        rows.append({"group": r["group"], "change": r["label"], "run_names": r["run_names"], "seeds": r["seeds"],
                     **parts, "d_baseline": studies.delta(get(r, "val_smoke_0.8"), get(ref, "val_smoke_0.8")),
                     "clear": "n/a" if r is ref else studies.clear_difference(
                         get(r, "val_smoke_0.8"), get(r, "val_smoke_0.8_sd"),
                         get(ref, "val_smoke_0.8"), get(ref, "val_smoke_0.8_sd")),
                     "status": "failed" if not r["ok"] else r["group"]})
    intro = [f"Held-out (test) site: **{split.capitalize()}**; training and validation on the other site.", "",
             "**Question:** does thermal fusion, fixed as in Phase 2 (heat thermal, modality dropout, thermal "
             "auxiliary loss, no leak outside the thermal view, smoke-aware gate), raise Active-fire recall under smoke "
             "over the RGB recall recipe without losing clean recall? Validation decides; test is reported. "
             f"Seeds {', '.join(map(str, seeds))}."]
    studies.write_table(folder, f"{STUDY_ID} - {TITLE} (held out: {split})", intro, rows, columns=COLUMNS,
                        delta_label="Δ val smoke-0.8 recall vs recipe")
    text = [f"# A4 verdict ({split})", "",
            f"Fusion helps if validation smoke-0.8 Active recall rises by more than {A4.NOISE} (precision >= "
            f"{A4.MIN_PRECISION}) and clean validation recall falls by no more than {A4.NOISE}.", "",
            "| Validation metric | Recipe (RGB) | Fusion | Gain | Fusion precision | Passes |",
            "|---|---|---|---|---|---|", *lines, "", f"**{'FUSION HELPS' if helps else 'FUSION DOES NOT HELP (yet)'}**",
            "", "Test (reported only): clean recall "
            f"{get(ref, 'test') or 0:.4f} -> {get(cand, 'test') or 0:.4f}; at the alarm threshold "
            f"{get(ref, 'test', 'active_op_recall') or 0:.4f} -> {get(cand, 'test', 'active_op_recall') or 0:.4f}; "
            f"smoke 0.8 {get(ref, 'test_smoke_0.8') or 0:.4f} -> {get(cand, 'test_smoke_0.8') or 0:.4f}; "
            f"fusion with thermal off {get(cand, 'test_thermal_off_1') or 0:.4f}."]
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
    parser.add_argument("--quick", action="store_true", help="train the fusion model for 1 epoch (a run check)")
    parser.add_argument("--screen", action="store_true", help=f"train {A4.SCREEN_EPOCHS} epochs and print history")
    args = parser.parse_args()
    base = study.load_base(args)
    if args.quick or args.screen:
        epochs, label = (1, "quick") if args.quick else (A4.SCREEN_EPOCHS, "screen")
        short(base, study.split_list(args.split)[0], epochs, label)
        return
    seeds = args.seeds or [int(s) for s in base["studies"]["seeds"]]
    failed = [s for s in study.split_list(args.split) if not run_split(base, s, seeds)]
    if failed:
        raise SystemExit(f"A4 did not finish for {', '.join(failed)} (see ablation_errors.csv)")


if __name__ == "__main__":
    main()
