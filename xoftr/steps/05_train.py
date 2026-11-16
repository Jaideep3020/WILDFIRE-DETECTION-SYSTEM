"""STEP 5 - train ONE segmentation model (a single experiment, any configuration).

  python steps/05_train.py --split graminoid --model cmx_gated --backbone mit_b0 --registration provided
  python steps/05_train.py --split graminoid --model rgb --backbone mit_b2

Models: rgb, thermal, early (stacked input), cmx, cmx_gated.  Registration: provided (dataset homography),
rgb (no thermal), xoftr, xoftr_fallback, xoftr_pooled (+ --xoftr-weights finetuned for fine-tuned XoFTR).
Needs: step 1 (and steps 2-3 for XoFTR variants; the aligned cache is built here if missing).
Resumes from the last finished epoch; finished runs are skipped.

Saved: <results>/<run_name>/{config.json,history.csv,history.json,best.pt,last.pt,train_done.json}
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _experiment_args
from wildfire import progress, study


def main():
    args, base, splits, overrides = _experiment_args.build(__doc__)
    for split in splits:
        cfg = study.configure(base, overrides, split)
        with progress.track(base["output_root"], "05_train", split, run=cfg["run_name"]) as t:
            score = study.run_experiment(cfg, stage="train")
            t.item(cfg["run_name"], "done" if score is not None else "failed", f"best val mIoU {score}")
            print(f"Run folder: {Path(cfg['output_root']) / cfg['run_name']}  (history.csv has every epoch)")


if __name__ == "__main__":
    main()
