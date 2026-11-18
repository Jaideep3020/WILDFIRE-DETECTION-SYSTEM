"""Tests for the ablation studies (ablations/, wildfire/studies.py): so far the A1 baseline study."""
import copy
import random
from pathlib import Path

import pytest
import torch

from test_pipeline import fake_xoftr_checkpoint, make_records, run_script
from wildfire import studies
from wildfire.common import PROJECT, load_config, normalize_config, read_json, write_json


@pytest.fixture
def scfg(tmp_path):
    cfg = load_config(PROJECT / "config.json")
    cfg.update(device="cpu", cache_root=str(tmp_path / "cache"), output_root=str(tmp_path / "runs"), run_name="smoke")
    cfg["registration"]["method"] = "provided"
    cfg["model"].update(pretrained=False, decoder_dim=32)
    cfg["data"].update(crop_size=64, stride=48, num_workers=0, working_long_side=0, patches_per_image=1)
    cfg["training"].update(epochs=1, batch_size=2, amp=False)
    cfg["studies"]["epochs"] = 1
    return cfg


def test_new_switches_default_to_the_original_recipe(scfg):
    cfg = normalize_config(copy.deepcopy(scfg))
    assert cfg["training"]["class_weights"] is True and cfg["data"]["flip"] is True
    old = copy.deepcopy(scfg)                       # a settings file written before these keys existed
    old["training"].pop("class_weights")
    old["data"].pop("flip")
    old.pop("studies")
    old = normalize_config(old)
    assert old["training"]["class_weights"] is True and old["data"]["flip"] is True and old["studies"]["epochs"] == 15


def test_vanilla_settings_switch_every_technique_off(scfg):
    cfg = studies.configure(scfg, studies.VANILLA, "canopy", 3)
    t, d = cfg["training"], cfg["data"]
    assert cfg["model"]["name"] == "early" and cfg["model"]["backbone"] == "mit_b0"
    assert cfg["registration"]["method"] == "provided" and d["thermal_repr"] == "color"
    assert t["class_weights"] is False and t["dice_weight"] == 0.0
    assert t["thermal_dropout"] == 0.0 and t["rgb_corruption_probability"] == 0.0
    assert d["fire_crop_probability"] == 0.0 and d["flip"] is True and t["epochs"] == 3
    assert studies.configure(scfg, studies.BASELINE_RGB, "canopy", 3)["model"]["name"] == "rgb"


def test_identical_settings_share_one_run_name(scfg):
    a = studies.configure(scfg, {**studies.VANILLA, "training.learning_rate": 1e-4}, "canopy", 3)
    b = studies.configure(scfg, {"training.learning_rate": 1e-4, **studies.VANILLA}, "canopy", 3)
    assert a["run_name"] == b["run_name"] and a["run_name"].startswith("S_canopy_early_provided_b0_color_e3_")
    assert studies.configure(scfg, studies.VANILLA, "canopy", 4)["run_name"] != a["run_name"]    # epochs differ
    assert studies.configure(scfg, studies.VANILLA, "canopy", 3)["run_name"] != a["run_name"]    # learning rate differs
    moved = copy.deepcopy(scfg)                     # the worker count does not change the name
    moved["data"]["num_workers"] = 7
    assert studies.configure(moved, studies.VANILLA, "canopy", 3)["run_name"] == \
           studies.configure(scfg, studies.VANILLA, "canopy", 3)["run_name"]


def test_flip_switch_turns_augmentation_off(tmp_path, scfg, monkeypatch):
    from wildfire.dataset import TrainingDataset
    from wildfire.registration import prepare_cache
    records = prepare_cache(scfg, make_records(tmp_path))
    cfg = copy.deepcopy(scfg)
    cfg["data"].update(fire_crop_probability=0.0)
    cfg["training"].update(rgb_corruption_probability=0.0, thermal_dropout=0.0)
    calls = []
    real_flip = __import__("numpy").flip
    monkeypatch.setattr("wildfire.dataset.np.flip", lambda *a, **k: calls.append(1) or real_flip(*a, **k))
    monkeypatch.setattr(random, "random", lambda: 0.0)   # every "maybe" fires
    cfg["data"]["flip"] = True
    TrainingDataset(records, cfg)[0]
    assert calls                                          # flips happen when switched on
    calls.clear()
    cfg["data"]["flip"] = False
    TrainingDataset(records, cfg)[0]
    assert not calls                                      # and never when switched off


def test_summary_reads_recall_and_missed_frames():
    per_class = {n: {"recall": 0.4, "precision": 0.5, "F1": 0.44, "IoU": 0.3} for n in ("active", "smoldering")}
    metrics = {"full_rgb": {"per_class": per_class, "mIoU": 0.3, "macro_Dice": 0.42},
               "frame_detection": {"active": {"TP": 6, "FN": 2, "FP": 1, "TN": 3}}}
    s = studies.summary(metrics)
    assert s["active_recall"] == 0.4 and s["missed_fire_frames"] == pytest.approx(0.25) and s["mIoU"] == 0.3
    assert studies.summary(None) is None


def test_a1_baseline_study_end_to_end(tmp_path, scfg, monkeypatch, capsys):
    from wildfire import progress, study
    from wildfire.registration import prepare_cache
    created = fake_xoftr_checkpoint()
    try:
        records = make_records(tmp_path)
        scfg["registration"]["resize"] = 128
        write_json(Path(scfg["cache_root"]) / "manifest_canopy.json", records)
        monkeypatch.setattr(study, "prepare", lambda c: prepare_cache(c, records))
        config = tmp_path / "cfg.json"
        write_json(config, scfg)
        root = Path(scfg["output_root"])
        folder = root / "studies" / "A1_baseline"
        torch.set_num_threads(2)

        run_script("ablations/A1_baseline/run.py", "--config", str(config), "--split", "canopy")
        table = (folder / "comparison_table.md").read_text(encoding="utf-8")
        for needle in ("Baseline: RGB only (vanilla)", "Vanilla multimodal: RGB + thermal stacked", "Val Active recall",
                       "Val Active precision", "Val missed fire frames", "Test Active recall", "reference (baseline)",
                       "carried forward", "XoFTR matching pairs"):
            assert needle in table, needle
        assert (folder / "comparison_table.csv").exists() and (folder / "matching_summary.json").exists()
        assert any((root / "matching_pairs").glob("*/sample0/matches.csv"))

        state = read_json(root / "studies" / "studies_state.json")
        a1 = state["studies"]["A1"]
        assert state["split"] == "canopy" and a1["done"] and a1["carried_forward"] == studies.VANILLA
        assert [r["role"] for r in a1["runs"]] == ["baseline", "multimodal"]
        for r in a1["runs"]:
            assert r["ok"] and r["val"]["active_recall"] is not None and r["test"] is not None
            run_cfg = read_json(root / r["run_name"] / "config.json")
            assert run_cfg["training"]["class_weights"] is False and run_cfg["training"]["dice_weight"] == 0.0
            history = read_json(root / r["run_name"] / "history.json")
            assert "val_active_recall" in history[0] and "val_active_precision" in history[0]
        assert read_json(progress.record_path(root, "study_A1_baseline", "canopy"))["status"] == "done"
        assert not (root / "ablation_errors.csv").exists(), (root / "ablation_errors.csv").read_text()

        trained = sorted(p.parent.name for p in root.glob("S_*/train_done.json"))
        run_script("ablations/A1_baseline/run.py", "--config", str(config), "--split", "canopy", "--no-matching")
        assert sorted(p.parent.name for p in root.glob("S_*/train_done.json")) == trained   # nothing retrained
        assert "A1 finished" in capsys.readouterr().out

        with pytest.raises(SystemExit):              # every study must use the same site
            run_script("ablations/A1_baseline/run.py", "--config", str(config), "--split", "graminoid", "--no-matching")
    finally:
        if created:
            created.unlink()
