"""STEP 16 - robustness tests for the final model and the baseline on both sites.

  python steps/16_final_robustness.py --splits both

Fog, smoke, darkness, blur and thermal-off tests (see step 7). Needs: step 15.
Saved: <results>/robustness_summary.csv and the per-test metrics inside each run folder.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wildfire import progress, study


def main():
    parser = study.common_parser(__doc__, default_split="both")
    parser.add_argument("--ablation-split", default="graminoid")
    args = parser.parse_args()
    base = study.load_base(args)
    state = study.State(base, study.split_list(args.ablation_split)[0])
    final = state.data.get("final")
    if not final:
        raise SystemExit("Run steps/15_final_runs.py first.")
    with progress.track(base["output_root"], "16_final_robustness", args.split) as t:
        for split in study.split_list(args.split):
            for overrides in dict.fromkeys([tuple(sorted(study.BASELINE.items())), tuple(sorted(final["overrides"].items()))]):
                study.robustness(study.configure(base, dict(overrides), split), tracker=t)
    print(f"Summary: {base['output_root']}/robustness_summary.csv")


if __name__ == "__main__":
    main()
