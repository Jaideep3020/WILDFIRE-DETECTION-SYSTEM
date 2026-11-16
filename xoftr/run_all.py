"""OPTIONAL convenience: run the step scripts one after another (each is still a separate script).

  python run_all.py --quick           # reduced settings
  python run_all.py --from 11         # continue from step 11 after an interruption

Stops at the first step that fails, so you see exactly where. Every step can also be run on its own
(see README). Progress is recorded per step; `python status.py` shows it.
"""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="local_config.json")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--from", dest="start", type=int, default=1, help="first step number to run")
    args = parser.parse_args()
    cfg = ["--config", args.config]
    quick = ["--quick"] if args.quick else []
    fusion = ["--fusion", "rgb,cmx_gated", "--backbones", "mit_b0"] if args.quick else []
    plan = [(1, "01_data.py", ["--split", "both"]), (2, "02_match_pairs.py", ["--split", "both"]),
            (3, "03_finetune_xoftr.py", ["--split", "both"]), (4, "04_registration_study.py", ["--split", "both"] + quick),
            (10, "10_baseline.py", []), (11, "11_ablation_fusion.py", fusion),
            (12, "12_ablation_registration.py", quick), (13, "13_ablation_preprocessing.py", []),
            (14, "14_ablation_regularization.py", []), (15, "15_final_runs.py", ["--split", "both"]),
            (16, "16_final_robustness.py", ["--split", "both"]), (17, "17_report.py", [])]
    if args.quick:   # the quick check stays on one site
        plan = [(n, s, [x if x != "both" else "graminoid" for x in a]) for n, s, a in plan]
    for number, script, extra in plan:
        if number < args.start:
            continue
        command = [sys.executable, str(HERE / "steps" / script), *cfg, *extra]
        print(f"\n######## step {number}: {' '.join(command[1:])}", flush=True)
        if subprocess.run(command).returncode != 0:
            raise SystemExit(f"step {number} ({script}) failed; fix it, then rerun with --from {number}")


if __name__ == "__main__":
    main()
