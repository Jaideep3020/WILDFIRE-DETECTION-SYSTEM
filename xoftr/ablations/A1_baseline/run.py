"""A1 - Baseline and matching pairs: what does a plain model reach with no special techniques?

  python ablations/A1_baseline/run.py --split both --seeds 42 43 44   # both directions, 3 seeds (recommended)
  python ablations/A1_baseline/run.py                                 # graminoid held out, seeds from the config
  python ablations/A1_baseline/run.py --no-matching                   # skip the XoFTR matching pairs

--split: the held-out (test) site. graminoid = train/validate on Canopy, test on Graminoid; canopy = the reverse;
both = run both directions (each gets its own folder and table under <results>/studies/<split>/).
--seeds: train each setting once per seed; tables show mean ± spread (default: studies.seeds in the config).

Needs: steps/00_make_config.py and steps/01_data.py (the dataset audit); weights/weights_xoftr_640.ckpt for the
matching pairs. Runs, per split, in order:
  1. XoFTR matching pairs for every image (pretrained weights) and their quality summary;
  2. Baseline: RGB only, vanilla                  -> every later "Δ vs baseline" is measured against it;
  3. Vanilla multimodal: RGB + thermal stacked    -> carried forward to the next study.
Vanilla = MiT-B0, plain cross-entropy (no class weights, no Dice), random crops + flips only, no thermal
dropout, no RGB corruption, colour thermal, the dataset's homography. Checkpoint kept by validation Active recall
(with a minimum Active precision). Re-running skips everything already trained and evaluated and rewrites the table.
"""
import argparse
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wildfire import progress, study, studies
from wildfire.common import write_json

STUDY_ID, FOLDER, TITLE = "A1", "A1_baseline", "Baseline and matching pairs"
OTHER_SITE = {"graminoid": "Canopy", "canopy": "Graminoid"}


def matching_pairs(base, split, folder, tracker):
    """XoFTR matches for every image + alignment quality (also builds the cache that A6 will reuse)."""
    if not study.xoftr_available():
        print("[A1] weights/weights_xoftr_640.ckpt missing: matching pairs skipped (copy it into xoftr/weights/)")
        tracker.item("matching pairs", "skipped", "XoFTR checkpoint missing")
        return None
    from wildfire.registration import registration_summary
    print(f"\n[A1] XoFTR matching pairs for every image (pretrained weights), split {split}")
    cfg = study.configure(base, {"registration.method": "xoftr"}, split)
    try:
        result = registration_summary(study.prepare(cfg))
    except Exception as error:
        traceback.print_exc()
        tracker.item("matching pairs", "failed", f"{type(error).__name__}: {error}")
        return None
    write_json(folder / "matching_summary.json", result)
    tracker.item("matching pairs", "done", result)
    return result


def run_split(base, split, seeds, no_matching):
    record = studies.StudyRecord(base, split)
    folder = record.folder(FOLDER)
    epochs = record.epochs()
    with progress.track(base["output_root"], f"study_{FOLDER}", split) as tracker:
        matching = None if no_matching else matching_pairs(base, split, folder, tracker)
        runs = []
        for role, label, overrides in (("baseline", "Baseline: RGB only (vanilla)", studies.BASELINE_RGB),
                                       ("multimodal", "Vanilla multimodal: RGB + thermal stacked", studies.VANILLA)):
            entry = studies.run_seeds(base, overrides, split, epochs, seeds)
            entry.update(role=role, label=label, overrides=dict(overrides))
            runs.append(entry)
            for one in entry["per_seed"]:
                tracker.item(one["run_name"], "done" if one["ok"] else "failed", studies.short({**one, "seeds": [one["seed"]]}))

        rgb, multimodal = runs
        base_val, base_sd = rgb["val"] or {}, rgb["val_sd"] or {}
        rows = []
        for r in runs:
            val, sd = r["val"] or {}, r["val_sd"] or {}
            rows.append({"group": "baseline", "change": r["label"], "run_names": r["run_names"], "seeds": r["seeds"],
                         "val": r["val"], "val_sd": r["val_sd"], "test": r["test"], "test_sd": r["test_sd"],
                         "d_baseline": studies.delta(val.get("active_recall"), base_val.get("active_recall")),
                         "clear": "n/a" if r is rgb else studies.clear_difference(
                             val.get("active_recall"), sd.get("active_recall"),
                             base_val.get("active_recall"), base_sd.get("active_recall")),
                         "status": ("failed" if not r["ok"] else "reference (baseline)" if r is rgb else "carried forward")})
        intro = [f"Held-out (test) site: **{split.capitalize()}**; training and validation on "
                 f"**{OTHER_SITE[split]}**.", "",
                 "What does a plain model reach with no special techniques, with RGB only and with RGB + thermal?", "",
                 "**Vanilla** = MiT-B0 encoder, plain cross-entropy (no class weights, no Dice), random crops and flips "
                 "only, no thermal dropout, no RGB corruption, colour thermal, the dataset's homography for alignment. "
                 f"{epochs} epochs per run, seeds {', '.join(map(str, seeds))}; checkpoint kept by validation Active "
                 f"recall (Active precision at least {base['studies']['min_active_precision']}).", "",
                 "- **Baseline (RGB only)**: every later 'Δ vs baseline' is measured against it.",
                 "- **Vanilla multimodal (RGB + thermal stacked)**: carried forward, so the next studies add one "
                 "technique at a time on top of it.", "",
                 "**Focus: Active-fire recall**, as pixel recall (how much of the fire is outlined) and frame recall "
                 "(was the fire noticed). Read both with Active precision: recall that rises while precision collapses "
                 "means the model is flooding the image with false fire."]
        if matching:
            intro += ["", "**XoFTR matching pairs (pretrained, every image):** "
                      + ", ".join(f"{k.replace('_', ' ')} {round(v, 2) if isinstance(v, float) else v}"
                                  for k, v in matching.items())
                      + ". Matches and previews: `matching_pairs/`; aligned inputs: `preprocessed/`."]
        studies.write_table(folder, f"{STUDY_ID} - {TITLE} (held out: {split})", intro, rows)
        record.data["studies"][STUDY_ID] = {"title": TITLE, "runs": runs, "matching": matching, "epochs": epochs,
                                            "seeds": seeds, "select_metric": base["studies"]["select_metric"],
                                            "min_active_precision": base["studies"]["min_active_precision"],
                                            "carried_forward": dict(studies.VANILLA),
                                            "winner": multimodal["run_names"], "done": rgb["ok"] and multimodal["ok"]}
        record.save()
    done = record.data["studies"][STUDY_ID]["done"]
    print(f"\nA1 ({split}) {'finished' if done else 'did NOT finish'}. Baseline val Active recall "
          f"{base_val.get('active_recall')}; multimodal {(multimodal['val'] or {}).get('active_recall')}.")
    print(f"Check: {folder / 'comparison_table.md'}")
    return done


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="local_config.json", help="settings file written by steps/00_make_config.py")
    parser.add_argument("--split", default="graminoid", help="held-out site: graminoid, canopy or both")
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="seeds per setting, e.g. --seeds 42 43 44 (default: studies.seeds in the config)")
    parser.add_argument("--no-matching", action="store_true", help="skip the XoFTR matching pairs")
    args = parser.parse_args()
    base = study.load_base(args)
    seeds = args.seeds or [int(s) for s in base["studies"]["seeds"]]
    failed = [split for split in study.split_list(args.split) if not run_split(base, split, seeds, args.no_matching)]
    if failed:
        raise SystemExit(f"A1 did not finish for {', '.join(failed)} (see ablation_errors.csv); fix the problem and rerun it.")


if __name__ == "__main__":
    main()
