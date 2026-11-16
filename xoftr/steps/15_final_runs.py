"""STEP 15 - final models: the winning setting and the baseline, on BOTH held-out sites.

  python steps/15_final_runs.py --splits both

Trains (if needed) and evaluates both, saving segmentation masks, colour masks, overlays and region files
for every test image. For the second site the aligned inputs and, if the winner uses fine-tuned XoFTR, its
checkpoint must exist: run steps 1, 2 and 3 with --split canopy first (the script says so if not).
Needs: steps 10-14 (the winner is read from ablation_state.json).
Saved: <results>/<run_name>/evaluation/test/predictions/<image>/{labels.png,colour.png,overlay.jpg,
uncertainty.png,regions.json}; ablation_state.json["final"].
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wildfire import progress, study


def main():
    parser = study.common_parser(__doc__, default_split="both")
    parser.add_argument("--stage", choices=["train", "evaluate", "all"], default="all")
    parser.add_argument("--ablation-split", default="graminoid", help="split the ablation steps used")
    args = parser.parse_args()
    base = study.load_base(args)
    state = study.State(base, study.split_list(args.ablation_split)[0])
    best = state.data["best"]
    if best["score"] is None:
        raise SystemExit("No trained model found in ablation_state.json. Run steps 10-14 first.")
    print(f"Winning setting: {best['name']}  {best['overrides']}")
    final = state.data.setdefault("final", {"overrides": best["overrides"], "final_runs": [], "baseline_runs": []})
    final["overrides"] = best["overrides"]
    with progress.track(base["output_root"], "15_final_runs", args.split, winner=best["name"]) as t:
        for split in study.split_list(args.split):
            for label, overrides in (("baseline", study.BASELINE), ("final", best["overrides"])):
                cfg = study.configure(base, overrides, split)
                score = study.run_experiment(cfg, stage=args.stage, save_predictions=True)
                key = "baseline_runs" if label == "baseline" else "final_runs"
                if cfg["run_name"] not in final[key]:
                    final[key].append(cfg["run_name"])
                t.item(f"{label}:{cfg['run_name']}", "done" if score is not None else "failed", f"val mIoU {score}")
                state.save()


if __name__ == "__main__":
    main()
