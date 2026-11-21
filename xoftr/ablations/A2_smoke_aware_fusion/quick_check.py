"""A2 step F4 - short training of the proposed model, then the visibility-head check, BEFORE a full run.

  python ablations/A2_smoke_aware_fusion/quick_check.py              # 4 epochs (~40 min), then diagnose_visibility
  python ablations/A2_smoke_aware_fusion/quick_check.py --epochs 3

Trains a2_settings.PROPOSED for a few epochs (its own run folder: the epoch count is part of the run name, so the
full run is never mixed with it) and scores its visibility head on validation with diagnose_visibility.diagnose.
PASS (the rules in diagnose_visibility: finds the unseen test smoke at levels 0.5 and 0.8 at about the right density,
says where it is, and stays quiet on clear images) -> run the claim check:
  python ablations/A2_smoke_aware_fusion/run.py --only rgb_ref proposed
FAIL -> the head still does not find unseen smoke; fix it before spending ~3 h on a full run.
Writes <run>/diagnose_visibility/VISIBILITY.md and a copy at <results>/studies/<split>/A2_smoke_aware_fusion/
QUICK_CHECK.md.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
import a2_settings as A2
from diagnose_visibility import diagnose
from wildfire import study, studies
from wildfire.common import read_json, run_dir, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="local_config.json")
    parser.add_argument("--split", default="graminoid")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--images", type=int, default=40)
    args = parser.parse_args()
    base = study.load_base(args)
    split = study.split_list(args.split)[0]
    cfg = studies.configure(base, A2.PROPOSED, split, args.epochs)
    print(f"[quick check] {cfg['run_name']}: {args.epochs} epochs of the proposed model")
    study.run_experiment(cfg, stage="train")
    output = run_dir(cfg)
    if not (output / "train_done.json").exists():   # an error mid-run leaves an early best.pt behind: do not judge it
        raise SystemExit(f"Training of {output} did not finish (no train_done.json); see the log above")
    # Judge the head after ALL epochs (last.pt): best.pt is chosen by fire recall and can be an early epoch whose
    # visibility head has barely trained. Its epoch is reported for reference.
    done = read_json(output / "train_done.json")
    result, L = diagnose(output / "last.pt", args.images)
    L += ["", f"Judged: last.pt (after {done.get('epochs_completed')} epochs). best.pt (kept by validation Active "
              f"recall) is epoch {done.get('best_epoch')}."]
    out = output / "diagnose_visibility"
    out.mkdir(parents=True, exist_ok=True)
    text = "\n".join(L) + "\n"
    (out / "VISIBILITY.md").write_text(text, encoding="utf-8")
    write_json(out / "visibility.json", result)
    summary = Path(base["output_root"]) / "studies" / split / "A2_smoke_aware_fusion"
    summary.mkdir(parents=True, exist_ok=True)
    (summary / "QUICK_CHECK.md").write_text(text + f"\nRun: `{cfg['run_name']}` ({args.epochs} epochs)\n", encoding="utf-8")
    print(text)
    if result["pass"]:
        print("PASS. Next: python ablations/A2_smoke_aware_fusion/run.py --only rgb_ref proposed")
    else:
        print("FAIL: the visibility head still does not find the unseen test smoke. Do not start the full run yet.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
