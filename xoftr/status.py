"""Show what has run, what is pending and what to run next.

  python status.py --config local_config.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wildfire import progress
from wildfire.common import read_json

ORDER = [("01_data", "load + audit data", "python steps/01_data.py --split both"),
         ("02_match_pairs", "XoFTR matching pairs", "python steps/02_match_pairs.py --split both"),
         ("03_finetune_xoftr", "fine-tune XoFTR", "python steps/03_finetune_xoftr.py --split both"),
         ("04_registration_study", "alignment variants", "python steps/04_registration_study.py --split both"),
         ("10_baseline", "baseline (RGB-only)", "python steps/10_baseline.py"),
         ("11_ablation_fusion", "ablation A: fusion x encoder", "python steps/11_ablation_fusion.py"),
         ("12_ablation_registration", "ablation B: alignment", "python steps/12_ablation_registration.py"),
         ("13_ablation_preprocessing", "ablation C: thermal pre-processing", "python steps/13_ablation_preprocessing.py"),
         ("14_ablation_regularization", "ablation D: regularisation", "python steps/14_ablation_regularization.py"),
         ("15_final_runs", "final runs + predictions", "python steps/15_final_runs.py --split both"),
         ("16_final_robustness", "robustness tests", "python steps/16_final_robustness.py --split both"),
         ("17_report", "summary report", "python steps/17_report.py")]


def count(path, pattern):
    return len(list(Path(path).glob(pattern))) if Path(path).exists() else 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="local_config.json")
    args = parser.parse_args()
    if not Path(args.config).is_file():
        print(f"{args.config} not found. Start with: python steps/00_make_config.py")
        return
    cfg = json.loads(Path(args.config).read_text())
    root = Path(cfg["output_root"])
    print(f"Results folder: {root}  ({'exists' if root.exists() else 'not created yet'})\n")
    latest = {}
    for record in progress.load_all(root):
        latest.setdefault(record["step"], {})[record["split"]] = record
    print(f"{'step':<28}{'what':<36}{'status per split'}")
    next_command = None
    for step, what, command in ORDER:
        per_split = latest.get(step, {})
        text = ", ".join(f"{s}: {r['status']}" for s, r in sorted(per_split.items())) or "-- not run"
        print(f"{step:<28}{what:<36}{text}")
        if next_command is None and not any(r["status"] in ("done", "done_with_problems") for r in per_split.values()):
            next_command = command
    print("\nArtifacts on Drive:")
    print(f"  matching pairs (images)   : {count(root, 'matching_pairs/*/*/matches.csv')}")
    print(f"  pre-processed (images)    : {count(root, 'preprocessed/*/*/info.json')}")
    for ft in sorted(root.glob("xoftr_finetune_*")):
        done = (ft / "done.json").exists()
        print(f"  {ft.name:<26}: {'finished, ' + str(read_json(ft / 'done.json')) if done else 'in progress / not finished'}")
    print(f"  trained models            : {count(root, '*/train_done.json')}")
    print(f"  evaluated models          : {count(root, '*/evaluation/test/metrics.json')}")
    errors = root / "ablation_errors.csv"
    print(f"  logged problems           : {max(0, len(errors.read_text().splitlines()) - 1) if errors.exists() else 0}"
          f"{'  (see ablation_errors.csv)' if errors.exists() else ''}")
    state = root / "ablation_state.json"
    if state.exists():
        best = read_json(state)["best"]
        print(f"  best validation so far    : {best['name']} (mIoU {best['score']})")
    print(f"\nNext: {next_command or 'all steps done - see FINAL_RESULTS.md'}")
    print("Full event log: progress_log.csv")


if __name__ == "__main__":
    main()
