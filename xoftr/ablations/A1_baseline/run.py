"""A1 - Baseline and matching pairs: what does a plain model reach with no special techniques?

  python ablations/A1_baseline/run.py                    # matching pairs + both baseline runs on graminoid
  python ablations/A1_baseline/run.py --no-matching      # skip the XoFTR matching pairs
  python ablations/A1_baseline/run.py --split canopy     # choose settings on the other site instead

Needs: steps/00_make_config.py and steps/01_data.py (the dataset audit); weights/weights_xoftr_640.ckpt for the
matching pairs. Runs, in order:
  1. XoFTR matching pairs for every image (pretrained weights) and their quality summary;
  2. Baseline: RGB only, vanilla                  -> every later "Δ vs baseline" is measured against it;
  3. Vanilla multimodal: RGB + thermal stacked    -> carried forward to the next study.
Vanilla = MiT-B0, plain cross-entropy (no class weights, no Dice), random crops + flips only, no thermal
dropout, no RGB corruption, colour thermal, the dataset's homography. <results>/studies/... gets the table.
Re-running skips everything already trained and evaluated and rewrites the table.
"""
import argparse
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wildfire import progress, study, studies
from wildfire.common import write_json

STUDY_ID, FOLDER, TITLE = "A1", "A1_baseline", "Baseline and matching pairs"


def matching_pairs(base, split, folder, tracker):
    """XoFTR matches for every image + alignment quality (also builds the cache that A6 will reuse)."""
    if not study.xoftr_available():
        print("[A1] weights/weights_xoftr_640.ckpt missing: matching pairs skipped (copy it into xoftr/weights/)")
        tracker.item("matching pairs", "skipped", "XoFTR checkpoint missing")
        return None
    from wildfire.registration import registration_summary
    print("\n[A1] XoFTR matching pairs for every image (pretrained weights)")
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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="local_config.json", help="settings file written by steps/00_make_config.py")
    parser.add_argument("--split", default="graminoid", help="held-out site used for the studies (graminoid or canopy)")
    parser.add_argument("--no-matching", action="store_true", help="skip the XoFTR matching pairs")
    args = parser.parse_args()
    base = study.load_base(args)
    split = study.split_list(args.split)[0]
    record = studies.StudyRecord(base, split)
    folder = record.folder(FOLDER)
    epochs = record.epochs()

    with progress.track(base["output_root"], f"study_{FOLDER}", split) as tracker:
        matching = None if args.no_matching else matching_pairs(base, split, folder, tracker)
        runs = []
        for role, label, overrides in (("baseline", "Baseline: RGB only (vanilla)", studies.BASELINE_RGB),
                                       ("multimodal", "Vanilla multimodal: RGB + thermal stacked", studies.VANILLA)):
            entry = studies.run(studies.configure(base, overrides, split, epochs))
            entry.update(role=role, label=label, overrides=dict(overrides))
            runs.append(entry)
            tracker.item(entry["run_name"], "done" if entry["ok"] else "failed", studies.short(entry))

        rgb, multimodal = runs
        baseline_recall = (rgb["val"] or {}).get("active_recall")
        rows = [{"group": "baseline", "change": r["label"], "run_name": r["run_name"], "val": r["val"], "test": r["test"],
                 "d_baseline": studies.delta((r["val"] or {}).get("active_recall"), baseline_recall),
                 "status": ("failed" if not r["ok"] else "reference (baseline)" if r is rgb else "carried forward")}
                for r in runs]
        intro = ["What does a plain model reach with no special techniques, with RGB only and with RGB + thermal?", "",
                 "**Vanilla** = MiT-B0 encoder, plain cross-entropy (no class weights, no Dice), random crops and flips "
                 "only, no thermal dropout, no RGB corruption, colour thermal, the dataset's homography for alignment. "
                 f"{epochs} epochs per run; checkpoint chosen by validation mIoU.", "",
                 "- **Baseline (RGB only)**: every later 'Δ vs baseline' is measured against it.",
                 "- **Vanilla multimodal (RGB + thermal stacked)**: carried forward, so the next studies add one "
                 "technique at a time on top of it.", "",
                 "**Focus: Active-fire recall** (share of Active-fire pixels found). Read it with Active precision: "
                 "recall that rises while precision collapses means the model is flooding the image with false fire."]
        if matching:
            intro += ["", "**XoFTR matching pairs (pretrained, every image):** "
                      + ", ".join(f"{k.replace('_', ' ')} {round(v, 2) if isinstance(v, float) else v}"
                                  for k, v in matching.items())
                      + ". Matches and previews: `matching_pairs/`; aligned inputs: `preprocessed/`."]
        studies.write_table(folder, f"{STUDY_ID} - {TITLE}", intro, rows)
        record.data["studies"][STUDY_ID] = {"title": TITLE, "runs": runs, "matching": matching, "epochs": epochs,
                                            "carried_forward": dict(studies.VANILLA), "winner": multimodal["run_name"],
                                            "done": rgb["ok"] and multimodal["ok"]}
        record.save()

    if not record.data["studies"][STUDY_ID]["done"]:
        raise SystemExit("A1 did not finish (see ablation_errors.csv); fix the problem and rerun it.")
    print(f"\nA1 finished. Baseline val Active recall {baseline_recall}; "
          f"multimodal {(multimodal['val'] or {}).get('active_recall')}.")
    print(f"Check: {folder / 'comparison_table.md'}")


if __name__ == "__main__":
    main()
