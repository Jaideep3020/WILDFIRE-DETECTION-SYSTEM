"""STEP 17 - collect everything into the summary tables and FINAL_RESULTS.md.

  python steps/17_report.py

Rebuilds ablation_summary.csv (with differences from the baseline) and robustness_summary.csv from all
finished runs on Drive, writes FINAL_RESULTS.md (short summary) and ABLATION_REPORT.md (explains the baseline, every
ablation step, how each variant differs, and the measured numbers), and prints the file status. Safe to run at any time.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wildfire import progress, study


def main():
    parser = study.common_parser(__doc__)
    args = parser.parse_args()
    base = study.load_base(args)
    root = Path(base["output_root"])
    with progress.track(root, "17_report", None) as t:
        state = study.State(base, study.split_list(args.split)[0])
        rows = study.collect_summary(root)
        robust = study.collect_robustness(root)
        study.write_report(root, state)
        report = study.write_ablation_report(root, state)
        t.item("tables", "done", f"{len(rows)} runs, {len(robust)} robustness rows")
    for name in ("registration_summary.csv", "ablation_summary.csv", "robustness_summary.csv", "ablation_errors.csv"):
        path = root / name
        print(f"\n=== {name}: {'present' if path.exists() else 'not created yet'}")
    print(f"\nReports: {root / 'FINAL_RESULTS.md'} and {root / 'ABLATION_REPORT.md'}")


if __name__ == "__main__":
    main()
