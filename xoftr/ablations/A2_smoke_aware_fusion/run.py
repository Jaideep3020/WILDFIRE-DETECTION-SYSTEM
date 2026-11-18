"""A2 - Robust fire detection under smoke and low visibility: CLAHE + XoFTR + supervised visibility-gated CMX.

Run the checks first (no training):
  python ablations/A2_smoke_aware_fusion/check_alignment.py     # S0: which alignment (prints the flags to use)
  python ablations/A2_smoke_aware_fusion/check_pipeline.py      # S1: inputs, labels, GPU memory on real data
Then:
  python ablations/A2_smoke_aware_fusion/run.py --only rgb_ref proposed      # S3: claim check (~2.5 h)
  python ablations/A2_smoke_aware_fusion/run.py                              # S4: + all ablations (~7-8 h)
  python ablations/A2_smoke_aware_fusion/run.py --only rgb_ref proposed --seeds 42 43 44 --split both   # S5
Options: --alignment / --matching-clahe (from check_alignment.py), --seeds, --split graminoid|canopy|both, --only.

Pipeline (a2_settings.py): RGB-only CLAHE after degradation; XoFTR (pretrained) on CLAHE-RGB vs raw thermal, pooled
per frame range, recorded fallback to the manual homography; training with smoke plumes (exact opacity), low light and
random scale; labels under dense smoke outside the thermal view ignored; CMX fusion whose per-stage gate =
alignment trust x sigma(net(features, predicted smoke opacity)), the opacity head supervised with the exact smoke;
5-class per-pixel segmentation; alarm threshold chosen on validation for recall at precision >= 0.3.

Settings: rgb_ref (claim reference), proposed, and ablations each removing one part (no_supervision,
alignment_gate, manual_alignment, no_clahe) plus naive early_fusion. Every run is scored on clean validation/test and
under test-time conditions (a smoke generator different from the training one, darkness, smoke at dusk, shifted /
missing / degraded thermal). Choice: highest VALIDATION Active recall under smoke 0.8 (precision >= the floor).
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
import a2_settings as A2
from wildfire import progress, study, studies
from wildfire.common import read_json

STUDY_ID, FOLDER, TITLE = "A2", "A2_smoke_aware_fusion", "Robust detection under smoke and low visibility"
OTHER_SITE = {"graminoid": "Canopy", "canopy": "Graminoid"}
REAL_SMOKE_LIST = HERE / "real_smoke_frames.txt"
REAL_SMOKE_SETTINGS = ("rgb_ref", "proposed", "early_fusion")
COLUMNS = [("val", "active_recall", "Val clean Active recall"),
           ("val_smoke_0.8", "active_recall", "Val smoke 0.8 Active recall"),
           ("val_smoke_0.8", "active_precision", "Val smoke 0.8 Active precision"),
           ("test", "active_recall", "Test clean recall"),
           ("test", "active_op_recall", "Test clean recall at alarm threshold"),
           ("test_smoke_0.6", "active_recall", "Test smoke 0.6 recall"),
           ("test_smoke_0.8", "active_recall", "Test smoke 0.8 recall"),
           ("test_smoke_0.8", "active_recall_in_thermal", "Test smoke 0.8 recall in thermal view"),
           ("test_smoke_0.8", "active_frame_recall", "Test smoke 0.8 frame recall"),
           ("test_smoke_0.8", "active_op_recall", "Test smoke 0.8 recall at alarm threshold"),
           ("test_smoke_0.8", "active_precision", "Test smoke 0.8 precision"),
           ("test_dark_smoke_0.8", "active_recall", "Test smoke 0.8 at dusk recall"),
           ("test_thermal_shift_20", "active_recall", "Test thermal shifted 20 px recall"),
           ("test_thermal_off_1", "active_recall", "Test thermal missing recall"),
           ("test_smoke_tdeg_0.8", "active_recall", "Test smoke 0.8 + weak thermal recall"),
           ("robustness", "active_recall", "Robustness (mean smoke recall / clean)"),
           ("test_smoke_0.8", "visibility_smoke_IoU", "Smoke-map IoU at 0.8 (visibility head)"),
           ("test_realsmoke", "active_recall", "Real smoky frames recall"),
           ("test_realsmoke", "active_frame_recall", "Real smoky frames frame recall"),
           ("test", "seconds_per_frame", "Seconds per frame")]


def get(entry, part, key="active_recall"):
    return (entry.get(part) or {}).get(key)


def real_smoke_ids(path=REAL_SMOKE_LIST):
    path = Path(path)
    if not path.exists():
        return None
    ids = {line.strip() for line in path.read_text(encoding="utf-8").splitlines()
           if line.strip() and not line.startswith("#")}
    return ids or None


def score_real_smoke(entry, base, overrides, split, epochs, ids):
    """Score each seed's run on the confirmed real smoky TEST frames (label test_realsmoke)."""
    from wildfire.evaluate import evaluate
    results = []
    for one in entry["per_seed"]:
        cfg = studies.configure(base, overrides, split, epochs, one["seed"])
        if not one["ok"]:
            continue
        if studies.metrics_file(cfg, "test_realsmoke") is None:
            subset = [r for r in study.prepare(cfg) if r["split"] == "test" and r["id"] in ids]
            if not subset:
                print("[A2] none of the ids in real_smoke_frames.txt are test frames of this split; skipped")
                return
            evaluate(cfg, subset, split="test", output_suffix="_realsmoke", save_outputs=False)
            study.free_memory()
        one["test_realsmoke"] = studies.summary(studies.metrics_file(cfg, "test_realsmoke"))
        results.append(one["test_realsmoke"])
    entry["test_realsmoke"], entry["test_realsmoke_sd"] = studies.aggregate(results)


def robustness(entry):
    clean = get(entry, "test")
    levels = [get(entry, f"test_smoke_{level:g}") for level in A2.SMOKE_LEVELS]
    levels = [v for v in levels if v is not None]
    return {"active_recall": (sum(levels) / len(levels) / clean) if levels and clean else None}


def run_split(base, split, seeds, names, method, clahe, real_smoke_list=REAL_SMOKE_LIST):
    record = studies.StudyRecord(base, split)
    folder = record.folder(FOLDER)
    epochs, floor = record.epochs(), base["studies"]["min_active_precision"]
    ids = real_smoke_ids(real_smoke_list)
    with progress.track(base["output_root"], f"study_{FOLDER}", split) as tracker:
        runs = {}
        for name, group, label, overrides, suite in A2.SETTINGS:
            if name not in names:
                continue
            overrides = A2.with_alignment(overrides, method, clahe)
            entry = studies.run_seeds(base, overrides, split, epochs, seeds, A2.SUITES[suite])
            if ids and name in REAL_SMOKE_SETTINGS:
                score_real_smoke(entry, base, overrides, split, epochs, ids)
            entry.update(name=name, group=group, label=label, overrides=overrides, suite=suite,
                         robustness=robustness(entry))
            runs[name] = entry
            for one in entry["per_seed"]:
                tracker.item(one["run_name"], "done" if one["ok"] else "failed",
                             f"val smoke-0.8 Active recall {get(one, A2.FOCUS)}")

        reference = runs.get(A2.CLAIM_REFERENCE, {})
        ref_mean, ref_sd = get(reference, A2.FOCUS), get(reference, A2.FOCUS + "_sd")
        candidates = [r for r in runs.values() if r["group"] != "reference" and r["ok"]
                      and (get(r, A2.FOCUS, "active_precision") or 0) >= floor and get(r, A2.FOCUS) is not None]
        winner = max(candidates, key=lambda r: get(r, A2.FOCUS), default=None)
        parts = sorted({p for _, _, _, _, suite in A2.SETTINGS for p in
                        ["val", "test", "test_realsmoke", *[studies.condition_label(*c) for c in A2.SUITES[suite]]]})
        rows = []
        for r in runs.values():
            status = ("failed" if not r["ok"] else "reference" if r["group"] == "reference" else
                      "carried forward" if r is winner else "")
            rows.append({"group": r["group"], "change": r["label"], "run_names": r["run_names"], "seeds": r["seeds"],
                         **{p: r.get(p) for p in parts}, **{p + "_sd": r.get(p + "_sd") for p in parts},
                         "robustness": r["robustness"],
                         "d_baseline": studies.delta(get(r, A2.FOCUS), ref_mean),
                         "clear": "n/a" if r is reference else studies.clear_difference(
                             get(r, A2.FOCUS), get(r, A2.FOCUS + "_sd"), ref_mean, ref_sd),
                         "status": status})
        alignment = read_json(folder / "alignment_check.json") if (folder / "alignment_check.json").exists() else None
        intro = [f"Held-out (test) site: **{split.capitalize()}**; training and validation on **{OTHER_SITE[split]}**.", "",
                 "**Question:** does RGB-only CLAHE + XoFTR alignment + a smoke-supervised, visibility- and "
                 "alignment-aware gated CMX fusion keep Active fire detectable under heavy smoke and low visibility?", "",
                 f"All runs: A1's vanilla recipe + smoke/darkness/scale training, labels under dense smoke outside the "
                 f"thermal view ignored, {epochs} epochs, seeds {', '.join(map(str, seeds))}, checkpoint by clean "
                 f"validation Active recall (precision >= {floor}), alarm threshold for recall at precision >= 0.3. "
                 f"Alignment: {method or A2.ALIGNMENT['registration.method']} with matching CLAHE "
                 f"{clahe if clahe is not None else A2.ALIGNMENT['registration.clahe']}"
                 + (" (see ALIGNMENT.md)." if alignment else "."), "",
                 "**Choice:** highest *validation* Active recall under smoke 0.8 with precision >= the floor, among "
                 f"non-reference settings. **Δ column:** that recall minus the RGB reference's ('{A2.SETTINGS[0][2]}'): "
                 "same preprocessing, same training data, no thermal.", "",
                 "Test conditions: smoke = a fractal plume generator never used in training; dusk = smoke then 50% "
                 "darkness; thermal shifted = residual misalignment; thermal missing = no thermal; weak thermal = "
                 "thermal blurred and faded (dense hot smoke). 'In thermal view' = pixels the thermal camera sees. "
                 "'At alarm threshold' = probability >= the threshold chosen on validation (the detection operating "
                 "point). Real smoky frames = test frames you confirmed in real_smoke_frames.txt (if any)."]
        studies.write_table(folder, f"{STUDY_ID} - {TITLE} (held out: {split})", intro, rows, columns=COLUMNS,
                            delta_label="Δ val smoke-0.8 recall vs RGB reference")
        record.data["studies"][STUDY_ID] = {
            "title": TITLE, "runs": list(runs.values()), "epochs": epochs, "seeds": seeds,
            "alignment": {"method": method or A2.ALIGNMENT["registration.method"],
                          "clahe": clahe if clahe is not None else A2.ALIGNMENT["registration.clahe"]},
            "choice": f"{A2.FOCUS} Active recall (precision >= {floor})",
            "winner": winner["name"] if winner else None,
            "carried_forward": dict(winner["overrides"]) if winner else None,
            "done": bool(runs) and all(r["ok"] for r in runs.values())}
        record.save()
    done = record.data["studies"][STUDY_ID]["done"]
    print(f"\nA2 ({split}) {'finished' if done else 'did NOT finish'}. Winner: {winner['label'] if winner else 'none'}.")
    print(f"Check: {folder / 'comparison_table.md'}")
    return done


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="local_config.json", help="settings file written by steps/00_make_config.py")
    parser.add_argument("--split", default="graminoid", help="held-out site: graminoid, canopy or both")
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="seeds per setting, e.g. --seeds 42 43 44 (default: studies.seeds in the config)")
    names = [s[0] for s in A2.SETTINGS]
    parser.add_argument("--only", nargs="+", choices=names, default=names, help="run only these settings")
    parser.add_argument("--alignment", default=None, choices=["xoftr_pooled", "xoftr_fallback", "xoftr", "provided"],
                        help="registration method for the settings that use XoFTR (default: a2_settings.ALIGNMENT)")
    parser.add_argument("--matching-clahe", default=None, choices=["none", "rgb", "both"])
    parser.add_argument("--real-smoke-list", default=str(REAL_SMOKE_LIST),
                        help="confirmed real smoky test frame ids, one per line (from find_smoky_frames.py)")
    args = parser.parse_args()
    base = study.load_base(args)
    seeds = args.seeds or [int(s) for s in base["studies"]["seeds"]]
    clahe = None if args.matching_clahe is None else {"none": False}.get(args.matching_clahe, args.matching_clahe)
    failed = [split for split in study.split_list(args.split)
              if not run_split(base, split, seeds, set(args.only), args.alignment, clahe, args.real_smoke_list)]
    if failed:
        raise SystemExit(f"A2 did not finish for {', '.join(failed)} (see ablation_errors.csv); fix the problem and rerun it.")


if __name__ == "__main__":
    main()
