"""Single entry point for all pipeline stages."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

from wildfire.common import load_config, run_dir, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["download", "audit", "prepare", "train", "evaluate", "calibrate", "robustness", "all"])
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force", action="store_true", help="recompute prepared cache")
    parser.add_argument("--checkpoint")
    parser.add_argument("--split", choices=["train", "val", "test"])
    parser.add_argument("--corruption", choices=["fog", "smoke", "dark", "blur", "thermal_off"], default="fog")
    parser.add_argument("--severity", type=float, default=0.3)
    parser.add_argument("--full-pipeline", action="store_true", help="rerun XoFTR on corrupted RGB, rather than fixed cached alignment")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if not 0 <= args.severity <= 1:
        parser.error("severity must be between zero and one")
    from wildfire.dataset import download_dataset, build_manifest, load_manifest
    from wildfire.registration import prepare_cache, prepared_records
    command = args.command
    if command in {"download", "all"}:
        download_dataset(cfg)
    if command in {"audit", "all"}:
        build_manifest(cfg)
    if command in {"prepare", "all"}:
        prepare_cache(cfg, load_manifest(cfg), force=args.force)
    if command in {"train", "all"}:
        from wildfire.train import train
        train(cfg, prepared_records(cfg), resume=args.resume)
    if command in {"calibrate", "all"}:
        from wildfire.evaluate import calibrate
        calibrate(cfg, prepared_records(cfg), checkpoint=args.checkpoint)
    if command in {"evaluate", "all"}:
        from wildfire.evaluate import evaluate
        evaluate(cfg, prepared_records(cfg), checkpoint=args.checkpoint, split=args.split)
    if command == "robustness":
        from wildfire.evaluate import evaluate
        if args.full_pipeline:
            altered = copy.deepcopy(cfg)
            altered["cache_root"] = str(Path(cfg["cache_root"]) / "robustness" / f"{args.corruption}_{args.severity:g}")
            records = [r for r in load_manifest(cfg) if r["split"] == (args.split or cfg["evaluation"]["split"])]
            records = prepare_cache(altered, records, force=args.force, rgb_corruption=args.corruption, severity=args.severity)
            # Cache already holds corrupted imagery; do not apply corruption twice.
            output = evaluate(cfg, records, checkpoint=args.checkpoint, split=args.split,
                              output_suffix=f"_{args.corruption}_{args.severity:g}_full_pipeline")
            write_json(output / "robustness_protocol.json", {"corruption": args.corruption, "severity": args.severity,
                       "scope": "full_pipeline_registration_and_segmentation", "synthetic": True})
        else:
            output = evaluate(cfg, prepared_records(cfg), checkpoint=args.checkpoint, split=args.split,
                              corruption=args.corruption, severity=args.severity, output_suffix="_fixed_alignment")
            write_json(output / "robustness_protocol.json", {"corruption": args.corruption, "severity": args.severity,
                       "scope": "segmentation_only_fixed_alignment", "synthetic": True})


if __name__ == "__main__":
    main()
