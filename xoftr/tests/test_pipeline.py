import copy
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from PIL import Image

from wildfire.common import PROJECT, load_config, read_json, write_json
from wildfire.dataset import read_mask, supplied_homography, load_cached
from wildfire.metrics import confusion_matrix, summarize
from wildfire.registration import estimate_homography, prepare_cache, XoFTRMatcher
from wildfire.model import WildfireCMX, segmentation_loss
from wildfire.inference import tile_starts, predict_tiled
from wildfire.anomaly import anomaly_candidates


@pytest.fixture
def cfg(tmp_path):
    cfg = load_config(PROJECT / "config.json")
    cfg.update(device="cpu", cache_root=str(tmp_path / "cache"), output_root=str(tmp_path / "runs"), run_name="smoke")
    cfg["registration"]["method"] = "provided"
    cfg["model"].update(pretrained=False, decoder_dim=32)
    cfg["data"].update(crop_size=64, stride=48, num_workers=0, working_long_side=0, patches_per_image=1)
    cfg["training"].update(epochs=1, batch_size=2, amp=False)
    return cfg


def make_records(tmp_path):
    records = []
    rng = np.random.default_rng(7)
    for index, split in enumerate(["train", "train", "val", "test"]):
        folder = tmp_path / f"sample{index}"
        folder.mkdir()
        rgb = rng.integers(0, 255, (64, 96, 3), dtype=np.uint8)
        ir = cv2.resize(rgb, (48, 32))
        label = np.full((64, 96), 3, np.uint8)
        for class_id in range(5):
            label[8:40, class_id*16:(class_id+1)*16] = class_id
        Image.fromarray(rgb).save(folder / "rgb.png")
        Image.fromarray(ir).save(folder / "ir.png")
        (folder / "mask.txt").write_bytes((label + 49).tobytes())
        write_json(folder / "homography.json", {"subsets": [{"frame_start": "f00300.png", "frame_end": "f00600.png",
                   "matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 1]]}]})
        records.append({"id": f"sample{index}", "frame": "f00300", "split": split, "unit": "Canopy", "clip": f"clip{index}",
            "rgb": str(folder / "rgb.png"), "ir": str(folder / "ir.png"), "mask": str(folder / "mask.txt"),
            "homography": str(folder / "homography.json"), "width": 96, "height": 64, "ir_width": 48, "ir_height": 32,
            "sync_gap_s": 0.03, "class_counts": np.bincount(label.ravel(), minlength=5).tolist()})
    return records


def test_mask_keeps_unknown_and_rejects_bad_labels(tmp_path):
    p = tmp_path / "mask.txt"
    p.write_text("123451\n")
    assert read_mask(p, 2, 3).tolist() == [[0, 1, 2], [3, 4, 0]]
    p.write_text("123450")
    with pytest.raises(ValueError):
        read_mask(p, 2, 3)


def test_homography_direction_and_range(tmp_path, cfg):
    record = make_records(tmp_path)[0]
    H = supplied_homography(record["homography"], "f00300")
    assert H[0, 0] == 2
    with pytest.raises(ValueError):
        supplied_homography(record["homography"], "f00900")
    xx, yy = np.meshgrid(np.linspace(2, 45, 6), np.linspace(2, 29, 5))
    ir = np.float32(np.stack([xx.ravel(), yy.ravel()], axis=-1))
    rgb = 2 * ir
    estimate, report = estimate_homography(rgb, ir, (64, 96, 3), (32, 48, 3), cfg["registration"])
    assert report["accepted"]
    assert np.allclose(estimate, H, atol=1e-3)


def test_metrics_score_unknown():
    target = np.array([0, 1, 2, 3, 4])
    result = summarize(confusion_matrix(target, target))
    assert result["mIoU"] == result["macro_F1"] == 1
    wrong = summarize(confusion_matrix(target, np.zeros(5, int)))
    assert wrong["per_class"]["unknown"]["IoU"] == 0


def test_tiling_covers_edges():
    assert tile_starts(65, 64, 48) == [0, 1]
    assert tile_starts(32, 64, 48) == [0]


def test_no_thermal_leakage_when_invalid(cfg):
    torch.set_num_threads(2)
    model = WildfireCMX(cfg).eval()
    rgb = torch.rand(1, 3, 64, 64)
    valid = torch.zeros(1, 1, 64, 64)
    with torch.no_grad():
        a = model(rgb, torch.zeros_like(rgb), valid, torch.ones(1))
        b = model(rgb, torch.randn_like(rgb) * 100, valid, torch.ones(1))
    assert a.shape == (1, 5, 64, 64)
    assert torch.allclose(a, b, atol=1e-6)


def test_anomaly_rejects_colour_palette(cfg):
    options = dict(cfg["anomaly"], enabled=True, representation="verified_grayscale")
    image = np.zeros((64, 64, 3), np.uint8)
    image[:, :, 0] = 255
    candidate, report = anomaly_candidates(image, options)
    assert candidate is None and not report["available"]


def test_training_evaluation_and_exports(tmp_path, cfg):
    from wildfire.train import train
    from wildfire.evaluate import evaluate, calibrate
    torch.set_num_threads(2)
    records = prepare_cache(cfg, make_records(tmp_path))
    checkpoint = train(cfg, records)
    assert checkpoint.exists()
    # Epoch-boundary resume must load model, optimizer and RNG without restarting training.
    assert train(cfg, records, resume=True) == checkpoint
    calibrate(cfg, records)
    result = evaluate(cfg, records)
    metrics = read_json(result / "metrics.json")
    assert metrics["frames"] == 1
    assert metrics["full_rgb"]["per_class"]["unknown"]["support_pixels"] > 0
    mask = np.asarray(Image.open(result / "predictions" / "sample3" / "labels.png"))
    assert mask.shape == (64, 96) and mask.min() >= 1 and mask.max() <= 5
    assert (result / "confusion_matrix.png").exists()
    assert (result / "predictions" / "sample3" / "regions.json").exists()


def test_xoftr_real_checkpoint_forward(cfg):
    if not Path(cfg["registration"]["checkpoint"]).is_file():
        pytest.skip("XoFTR checkpoint not bundled")
    torch.set_num_threads(2)
    cfg["registration"].update(method="xoftr", resize=128)
    matcher = XoFTRMatcher(cfg)
    rng = np.random.default_rng(123)
    image = rng.integers(0, 255, (96, 128, 3), dtype=np.uint8)
    rgb_points, ir_points, confidence = matcher(image, image)
    assert rgb_points.shape == ir_points.shape
    assert len(rgb_points) == len(confidence)
    assert rgb_points.shape[1] == 2
    assert torch.is_grad_enabled()  # Matching must not disable subsequent training.


@pytest.mark.parametrize("mode", ["cmx", "rgb", "thermal", "early"])
def test_baseline_forward_modes(cfg, mode):
    cfg["model"]["name"] = mode
    model = WildfireCMX(cfg).eval()
    with torch.no_grad():
        output = model(torch.rand(1, 3, 64, 64), torch.rand(1, 3, 64, 64),
                       torch.ones(1, 1, 64, 64), torch.ones(1))
    assert output.shape == (1, 5, 64, 64) and torch.isfinite(output).all()


def test_bad_sync_disables_thermal_without_dropping_sample(tmp_path, cfg):
    records = make_records(tmp_path)
    records[0]["sync_gap_s"] = 0.8
    prepared = prepare_cache(cfg, records)
    assert len(prepared) == len(records)
    d = load_cached(prepared[0])
    assert d["valid"].sum() == 0 and d["reliability"] == 0


def test_notebook_python_cells_compile():
    notebook = read_json(PROJECT / "xoftr_pipeline.ipynb")
    scripts = 0
    for i, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        lines = cell["source"]
        for line in lines:   # every `!python steps/...` command must name a script that exists
            if line.lstrip().startswith("!python "):
                target = line.split()[1]
                assert (PROJECT / target).is_file(), f"cell {i}: {target} does not exist"
                scripts += 1
        compile("".join(l for l in lines if not l.lstrip().startswith(("!", "%"))), f"notebook_cell_{i}", "exec")
    assert scripts >= 15


@pytest.mark.parametrize("count", [0, 3])
def test_matching_pairs_export(tmp_path, cfg, count):
    from wildfire.match_export import export_matches
    record = make_records(tmp_path)[0]
    path = tmp_path / "matches.npz"
    points = np.float32([[5, 5], [10, 10], [15, 15]])[:count]
    np.savez_compressed(path, rgb=points*2, ir=points, confidence=np.ones(count))
    report = tmp_path / "report.json"
    write_json(report, {"matrix": [[2,0,0],[0,2,0],[0,0,1]], "accepted": bool(count), "reliability": float(bool(count))})
    destination = export_matches(cfg, record, "test_signature", path, report)
    assert (destination / "matches.jpg").is_file()
    assert len((destination / "matches.csv").read_text().splitlines()) == count + 1
    assert read_json(destination / "registration.json")["split"] == record["split"]
    assert export_matches(cfg, record, "test_signature", path, report) == destination


def fake_xoftr_checkpoint():
    """Random-weight XoFTR checkpoint so the matching / fine-tuning code paths run without the real file."""
    import sys
    sys.path.insert(0, str(PROJECT / "vendor" / "xoftr"))
    from src.xoftr import XoFTR
    from src.config.default import get_cfg_defaults
    def lower(value):
        return {k.lower(): lower(v) for k, v in value.items()} if hasattr(value, "items") else value
    path = PROJECT / "weights" / "weights_xoftr_640.ckpt"
    if path.exists():
        return None
    path.parent.mkdir(exist_ok=True)
    torch.manual_seed(0)
    torch.save({"state_dict": XoFTR(lower(get_cfg_defaults())["xoftr"]).state_dict()}, path)
    return path


def run_script(name, *args):
    import runpy
    import sys
    old = sys.argv
    sys.argv = [name, *args]
    try:
        runpy.run_path(str(PROJECT / name), run_name="__main__")
    finally:
        sys.argv = old


def test_make_config_writes_valid_settings(tmp_path, capsys):
    out = tmp_path / "local_config.json"
    run_script("steps/00_make_config.py", "--workspace", str(tmp_path / "ws"), "--quick", "--out", str(out))
    cfg = load_config(out)
    assert cfg["training"]["epochs"] == 1 and cfg["output_root"].endswith("results_quicktest")
    assert cfg["data_root"].endswith("HotSightDataset") and cfg["drive_data_root"] == ""   # read from Drive in place
    assert cfg["device"] in ("cpu", "cuda")
    local = tmp_path / "local.json"
    run_script("steps/00_make_config.py", "--workspace", str(tmp_path / "ws"), "--data-mode", "local", "--out", str(local))
    local_cfg = load_config(local)   # off Colab, the local copy and cache live inside the workspace
    assert local_cfg["data_root"] in ("/content/HotSight", str(tmp_path / "ws" / "HotSight_local"))
    assert local_cfg["drive_data_root"].endswith("HotSightDataset")


def test_saved_audit_is_portable_across_machines(tmp_path, cfg):
    from wildfire import study
    from wildfire.dataset import load_manifest, resolve_paths, to_portable
    first = tmp_path / "laptop_a" / "HotSightDataset"
    records = []
    for i in range(2):
        folder = first / "Data" / "clip" / f"s{i}"
        folder.mkdir(parents=True)
        files = {k: str(folder / f"{k}.bin") for k in ("rgb", "ir", "mask", "homography")}
        for f in files.values():
            Path(f).write_bytes(b"x")
        records.append({"id": f"s{i}", **files})
    portable = to_portable(records, first)
    assert all(not Path(r[k]).is_absolute() for r in portable for k in ("rgb", "ir", "mask", "homography"))
    second = tmp_path / "laptop_b" / "elsewhere" / "HotSightDataset"   # same dataset, different location
    second.parent.mkdir(parents=True)
    first.rename(second)
    moved = resolve_paths(portable, second)
    assert all(Path(r[k]).is_file() for r in moved for k in ("rgb", "ir", "mask", "homography"))
    # a saved audit is restored without re-auditing when the data is reachable at the configured location
    cfg.update(data_root=str(second), split="canopy")
    write_json(Path(cfg["output_root"]) / "manifests" / "manifest_canopy.json", portable)
    study.ensure_manifest(cfg)
    assert Path(load_manifest(cfg)[0]["rgb"]).is_file()
    # ...and is refused (so the audit is redone) when the dataset is not there
    cfg["data_root"] = str(tmp_path / "missing")
    (Path(cfg["cache_root"]) / "manifest_canopy.json").unlink()
    with pytest.raises(SystemExit):
        study.ensure_manifest(cfg)


def test_audit_is_restored_from_drive_after_reset(tmp_path, cfg):
    from wildfire import study
    records = make_records(tmp_path)
    write_json(Path(cfg["output_root"]) / "manifests" / "manifest_canopy.json", records)   # saved by step 1
    cfg["split"] = "canopy"
    study.ensure_manifest(cfg)   # local cache is empty: must restore, not fail
    assert (Path(cfg["cache_root"]) / "manifest_canopy.json").exists()


def test_step_scripts_run_in_order(tmp_path, cfg, monkeypatch, capsys):
    from wildfire import progress, study
    from wildfire.registration import prepare_cache
    created = fake_xoftr_checkpoint()
    try:
        records = make_records(tmp_path)
        cfg["registration"]["resize"] = 128
        cfg["xoftr_finetune"] = {"epochs": 2, "batch_size": 2, "height": 256, "width": 320, "freeze_backbone_epochs": 1}
        write_json(Path(cfg["cache_root"]) / "manifest_canopy.json", records)
        monkeypatch.setattr(study, "prepare", lambda c: prepare_cache(c, records))
        monkeypatch.setattr(study, "ROBUSTNESS", [("smoke", 0.5), ("thermal_off", 1.0)])
        config = tmp_path / "cfg.json"
        write_json(config, cfg)
        base = ["--config", str(config)]
        root = Path(cfg["output_root"])
        torch.set_num_threads(2)

        # An ablation step must refuse to run before the step it depends on.
        with pytest.raises(SystemExit):
            run_script("steps/11_ablation_fusion.py", *base, "--split", "canopy")

        run_script("steps/02_match_pairs.py", *base, "--split", "canopy")
        run_script("steps/03_finetune_xoftr.py", *base, "--split", "canopy")
        run_script("steps/04_registration_study.py", *base, "--split", "canopy", "--quick")
        run_script("steps/10_baseline.py", *base, "--split", "canopy", "--stage", "train")   # train now, evaluate later
        assert not (root / "ablation_summary.csv").exists()
        run_script("steps/10_baseline.py", *base, "--split", "canopy", "--stage", "evaluate")
        run_script("steps/11_ablation_fusion.py", *base, "--split", "canopy", "--fusion", "rgb,cmx_gated", "--backbones", "mit_b0")
        run_script("steps/12_ablation_registration.py", *base, "--split", "canopy", "--quick")
        run_script("steps/13_ablation_preprocessing.py", *base, "--split", "canopy")
        run_script("steps/14_ablation_regularization.py", *base, "--split", "canopy")
        run_script("steps/05_train.py", *base, "--split", "canopy", "--model", "early", "--registration", "provided")
        run_script("steps/06_evaluate.py", *base, "--split", "canopy", "--model", "early", "--registration", "provided")
        run_script("steps/07_robustness.py", *base, "--split", "canopy", "--model", "early", "--registration", "provided")
        run_script("steps/15_final_runs.py", *base, "--split", "canopy", "--ablation-split", "canopy")
        run_script("steps/16_final_robustness.py", *base, "--split", "canopy", "--ablation-split", "canopy")
        run_script("steps/17_report.py", *base, "--split", "canopy")
        report = (root / "ABLATION_REPORT.md").read_text()
        import re
        for section in report.split("\n## ")[1:]:   # no run may be listed twice within one ablation or final table
            if not any(tag in section[:60] for tag in ("Baseline", "Ablation", "Final models")):
                continue   # (the robustness table lists each run once per corruption, on purpose)
            runs = re.findall(r"\| `([^`]+)` \|", section)
            assert len(runs) == len(set(runs)), section[:80]
        for needle in ("The baseline", "RGB-only, MiT-B0", "Ablation A", "Ablation B", "Ablation C", "Ablation D",
                       "Varied around", "Final models versus the baseline", "Robustness", "Alignment quality"):
            assert needle in report, needle
        readme = tmp_path / "README.md"
        readme.write_text("# t\n\n<!-- RESULTS:START -->\nTODO\n<!-- RESULTS:END -->\n\nafter\n")
        run_script("steps/18_export_results.py", *base, "--split", "canopy", "--out", str(tmp_path / "published"), "--dry-run",
                   "--readme", str(readme))
        assert "TODO" in readme.read_text()   # dry run touches nothing
        assert not (tmp_path / "published").exists()   # dry run copies nothing
        run_script("steps/18_export_results.py", *base, "--split", "canopy", "--out", str(tmp_path / "published"), "--readme", str(readme))
        text = readme.read_text()
        assert "TODO" not in text and "| Run | Split | Role |" in text and text.count("| Run | Split | Role |") == 1
        assert text.startswith("# t") and text.rstrip().endswith("after")   # surrounding README text untouched
        assert (tmp_path / "published" / "RESULTS_TABLE.md").exists()
        published = [p.relative_to(tmp_path / "published") for p in (tmp_path / "published").rglob("*") if p.is_file()]
        names = {p.as_posix() for p in published}
        assert {"ABLATION_REPORT.md", "ablation_summary.csv", "FINAL_RESULTS.md", "_export_info.json"} <= names
        assert any(n.endswith("history.csv") for n in names) and any(n.endswith("metrics.json") for n in names)
        # values only: no images, checkpoints, matches, matching pairs, pre-processed inputs or segmentation outputs
        assert not [n for n in names if n.endswith((".jpg", ".png", ".pt", ".ckpt", ".npz"))
                    or n.startswith(("matching_pairs", "preprocessed", "match_cache")) or "predictions" in n], sorted(names)
        run_script("status.py", *base)

        assert not (root / "ablation_errors.csv").exists(), (root / "ablation_errors.csv").read_text()
        for step in ("02_match_pairs", "03_finetune_xoftr", "04_registration_study", "10_baseline", "11_ablation_fusion",
                     "12_ablation_registration", "13_ablation_preprocessing", "14_ablation_regularization",
                     "05_train", "06_evaluate", "07_robustness", "15_final_runs", "16_final_robustness"):
            assert read_json(progress.record_path(root, step, "canopy"))["status"] == "done", step
        assert (root / "progress_log.csv").exists()
        assert any((root / "matching_pairs").glob("*/sample0/matches.csv"))
        assert any((root / "preprocessed").glob("*/sample0/alignment_overlay.jpg"))
        assert any((root / "match_cache").glob("*/sample0.npz"))
        assert (root / "xoftr_finetune_canopy" / "best.ckpt").exists()
        assert (root / "registration_summary.csv").exists()
        summary = (root / "ablation_summary.csv").read_text().splitlines()
        assert len(summary) >= 6 and "delta_test_mIoU_vs_baseline" in summary[0]
        state = read_json(root / "ablation_state.json")
        assert {"baseline", "fusion", "registration", "preprocessing", "regularization"} <= set(state["steps"])
        final = root / state["final"]["final_runs"][0] / "evaluation" / "test" / "predictions"
        assert any(final.glob("*/labels.png")) and any(final.glob("*/overlay.jpg"))
        assert len((root / "robustness_summary.csv").read_text().splitlines()) >= 5
        assert (root / "FINAL_RESULTS.md").exists()
        # Re-running a finished step must skip, not retrain or fail.
        run_script("steps/11_ablation_fusion.py", *base, "--split", "canopy", "--fusion", "rgb,cmx_gated", "--backbones", "mit_b0")
        assert "Next:" in capsys.readouterr().out
    finally:
        if created:
            created.unlink()


def test_check_setup_reports_clearly(tmp_path, capsys):
    run_script("check_setup.py", "--workspace", str(tmp_path / "missing_workspace"))
    out = capsys.readouterr().out
    assert "[ok] Python" in out and "failure(s)" in out
    assert "HotSight not found" in out and "fix:" in out      # missing items come with a fix line, not a crash
