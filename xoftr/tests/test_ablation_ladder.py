"""Tests for the ablation ladder (ablations/, wildfire/ladder.py) and the new training switches."""
import copy
from pathlib import Path

import pytest
import torch

from test_pipeline import fake_xoftr_checkpoint, make_records, run_script
from wildfire import ladder
from wildfire.common import PROJECT, load_config, normalize_config, read_json, write_json
from wildfire.model import segmentation_loss


@pytest.fixture
def lcfg(tmp_path):
    cfg = load_config(PROJECT / "config.json")
    cfg.update(device="cpu", cache_root=str(tmp_path / "cache"), output_root=str(tmp_path / "runs"), run_name="smoke")
    cfg["registration"]["method"] = "provided"
    cfg["model"].update(pretrained=False, decoder_dim=32)
    cfg["data"].update(crop_size=64, stride=48, num_workers=0, working_long_side=0, patches_per_image=1)
    cfg["training"].update(epochs=1, batch_size=2, amp=False)
    cfg["ladder"]["screen_epochs"] = 1
    return cfg


# ----------------------------------------------------------------------------- switches and losses
def test_defaults_keep_the_original_recipe(lcfg):
    cfg = normalize_config(copy.deepcopy(lcfg))
    t = cfg["training"]
    assert (t["loss"], t["class_weights"], t["tversky_weight"]) == ("ce", True, 0.0)
    assert cfg["data"]["flip"] is True and cfg["evaluation"]["active_threshold"] is None
    assert cfg["ladder"]["recall_target"] == 0.90
    old = copy.deepcopy(lcfg)                       # a settings file written before these keys existed
    for section, key in (("training", "loss"), ("training", "class_weights"), ("data", "flip")):
        old[section].pop(key)
    old.pop("ladder")
    assert normalize_config(old)["training"]["loss"] == "ce" and "ladder" in old
    bad = copy.deepcopy(lcfg)
    bad["training"]["loss"] = "hinge"
    with pytest.raises(ValueError):
        normalize_config(bad)


@pytest.mark.parametrize("options", [
    dict(),                                                    # vanilla: plain cross-entropy
    dict(dice_weight=0.5),
    dict(loss="focal"),
    dict(loss="focal", tversky_weight=0.5),
    dict(tversky_weight=0.5, dice_weight=0.5),
])
@pytest.mark.parametrize("weighted", [False, True])
def test_losses_are_finite_and_trainable(options, weighted):
    torch.manual_seed(0)
    logits = torch.randn(2, 5, 16, 16, requires_grad=True)
    target = torch.randint(0, 5, (2, 16, 16))
    target[:, :2] = 255                                        # ignored pixels
    weights = torch.rand(5) + 0.5 if weighted else None
    dice = options.pop("dice_weight", 0.0)
    loss = segmentation_loss(logits, target, weights, dice, **options)
    assert torch.isfinite(loss) and loss > 0
    loss.backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0


def test_focal_with_gamma_zero_equals_cross_entropy():
    torch.manual_seed(1)
    logits = torch.randn(2, 5, 8, 8)
    target = torch.randint(0, 5, (2, 8, 8))
    target[0, 0] = 255
    ce = segmentation_loss(logits, target, None, 0.0)
    focal = segmentation_loss(logits, target, None, 0.0, loss="focal", focal_gamma=0.0)
    assert torch.allclose(ce, focal, atol=1e-5)


def test_tversky_penalises_missed_fire_more_than_false_alarms():
    target = torch.full((1, 8, 8), 3)
    target[0, :4] = 0                                          # top half is Active fire
    def logits_for(pred):
        return torch.nn.functional.one_hot(pred, 5).permute(0, 3, 1, 2).float() * 20
    missed = target.clone(); missed[0, :2] = 3                 # half the fire predicted as background
    flooded = target.clone(); flooded[0, 4:6] = 0              # same number of background pixels called fire
    term = dict(tversky_weight=1.0, tversky_alpha=0.3, tversky_beta=0.7)
    plain_missed = segmentation_loss(logits_for(missed), target, None, 0.0)
    plain_flooded = segmentation_loss(logits_for(flooded), target, None, 0.0)
    t_missed = segmentation_loss(logits_for(missed), target, None, 0.0, **term) - plain_missed
    t_flooded = segmentation_loss(logits_for(flooded), target, None, 0.0, **term) - plain_flooded
    assert t_missed > t_flooded


# ----------------------------------------------------------------------------- run names and the selection rule
def test_identical_settings_share_one_run(lcfg):
    a = ladder.configure(lcfg, {**ladder.VANILLA, "training.learning_rate": 1e-4}, "canopy", 3)
    b = ladder.configure(lcfg, {"training.learning_rate": 1e-4, **ladder.VANILLA}, "canopy", 3)
    assert a["run_name"] == b["run_name"] and a["run_name"].startswith("L_canopy_early_provided_b0_color_e3_")
    assert ladder.configure(lcfg, ladder.VANILLA, "canopy", 4)["run_name"] != a["run_name"]        # epochs differ
    assert ladder.configure(lcfg, ladder.VANILLA, "canopy", 3)["run_name"] != a["run_name"]        # lr differs
    assert ladder.configure(lcfg, ladder.BASELINE_RGB, "canopy", 3)["model"]["name"] == "rgb"
    vanilla = ladder.configure(lcfg, ladder.VANILLA, "canopy", 3)
    assert vanilla["training"]["class_weights"] is False and vanilla["training"]["dice_weight"] == 0.0
    assert vanilla["data"]["fire_crop_probability"] == 0.0 and vanilla["training"]["thermal_dropout"] == 0.0


def entry(name, recall, precision=0.5, miou=0.3, f1=0.5, ok=True, reference=False):
    return {"run_name": name, "ok": ok, "reference": reference,
            "val": {"active_recall": recall, "active_precision": precision, "mIoU": miou, "active_F1": f1}}


RULES = {"min_recall_gain": 0.005, "max_precision_drop": 0.05, "max_miou_drop": 0.02}


def test_recall_rule_with_precision_and_miou_guards():
    origin = entry("origin", 0.50)
    flood = entry("flood", 0.90, precision=0.40)               # recall bought with precision: rejected
    blurry = entry("blurry", 0.70, miou=0.25)                  # recall bought with mIoU: rejected
    good = entry("good", 0.56, precision=0.47, miou=0.29)
    weaker = entry("weaker", 0.53)
    reference = entry("thermal_only", 0.95, reference=True)
    failed = entry("failed", None, ok=False)
    winner, reasons = ladder.choose(origin, [origin, flood, blurry, good, weaker, reference, failed], RULES)
    assert winner is good
    assert reasons["flood"].startswith("rejected: Active precision") and reasons["blurry"].startswith("rejected: mIoU")
    assert reasons["good"] == "chosen" and reasons["weaker"] == "not chosen: lower recall"
    assert reasons["thermal_only"] == "reference only" and reasons["failed"] == "failed or skipped"
    assert reasons["origin"] == "replaced"


def test_tiny_recall_gain_keeps_the_simpler_origin():
    origin = entry("origin", 0.50)
    tiny = entry("tiny", 0.503)
    winner, reasons = ladder.choose(origin, [origin, tiny], RULES)
    assert winner is origin and reasons["origin"] == "chosen (kept)"
    assert reasons["tiny"].startswith("not chosen: recall gain below")


def test_robust_studies_choose_by_mean_recall():
    origin = entry("origin", 0.50); origin["val"]["robust_recall"] = 0.40
    clean_only = entry("clean", 0.60); clean_only["val"]["robust_recall"] = 0.41
    robust = entry("robust", 0.52); robust["val"]["robust_recall"] = 0.50
    winner, _ = ladder.choose(origin, [origin, clean_only, robust], RULES, robust=True)
    assert winner is robust


def test_threshold_rows_reach_the_recall_target():
    import numpy as np
    thresholds = np.linspace(1, 0, 11).tolist()
    recall = [0.0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.86, 0.9, 0.95, 0.99, 1.0]
    precision = [1.0, 0.9, 0.85, 0.8, 0.75, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2]
    val = {"threshold": thresholds, "recall": recall, "precision": precision}
    rows = {r["label"]: r for r in ladder.threshold_rows(val, val, [0.85, 0.90])}
    assert rows["recall target 0.90"]["val_recall"] >= 0.90 and rows["recall target 0.90"]["threshold"] == pytest.approx(0.3)
    assert rows["recall target 0.85"]["threshold"] == pytest.approx(0.4)    # highest threshold that reaches it
    assert rows["recall target 0.90"]["test_precision"] == pytest.approx(0.5)
    assert "best F1 on validation" in rows


# ----------------------------------------------------------------------------- the studies end to end (synthetic data)
def test_studies_run_in_order_and_write_comparison_tables(tmp_path, lcfg, monkeypatch, capsys):
    from wildfire import study
    from wildfire.registration import prepare_cache
    created = fake_xoftr_checkpoint()
    try:
        records = make_records(tmp_path)
        lcfg["registration"]["resize"] = 128
        write_json(Path(lcfg["cache_root"]) / "manifest_canopy.json", records)
        monkeypatch.setattr(study, "prepare", lambda c: prepare_cache(c, records))
        monkeypatch.setattr(study, "ROBUSTNESS", [("smoke", 0.6), ("thermal_off", 1.0)])
        config = tmp_path / "cfg.json"
        write_json(config, lcfg)
        base = ["--config", str(config), "--split", "canopy"]
        root = Path(lcfg["output_root"])
        studies = root / "studies"
        torch.set_num_threads(2)

        with pytest.raises(SystemExit):                        # nothing may run before the baseline study
            run_script("ablations/run_study.py", "A2", *base, "--quick")

        run_script("ablations/A1_baseline.py", *base)
        a1 = (studies / "A1_baseline" / "comparison_table.md").read_text(encoding="utf-8")
        assert "Baseline: RGB only (vanilla)" in a1 and "Vanilla multimodal" in a1 and "Val Active recall" in a1
        assert (studies / "A1_baseline" / "matching_summary.json").exists()
        assert any((root / "matching_pairs").glob("*/sample0/matches.csv"))
        state = read_json(studies / "ladder_state.json")
        assert state["studies"]["A1"]["done"] and state["studies"]["A1"]["carried_forward"] == ladder.VANILLA

        with pytest.raises(SystemExit):                        # A3 needs A2 first ...
            run_script("ablations/run_study.py", "A3", *base, "--quick")
        for sid in ("A2", "A3", "A4", "A5", "A6", "A7", "A8", "A9"):
            run_script("ablations/run_study.py", sid, *base, "--quick")
            folder = studies / ladder.STUDIES[sid]["folder"]
            assert (folder / "comparison_table.md").exists() and (folder / "comparison_table.csv").exists(), sid
        state = read_json(studies / "ladder_state.json")
        assert all(state["studies"][sid]["done"] for sid in ladder.ORDER)
        assert [g["group"] for g in state["studies"]["A3"]["groups"]] == \
               ["class weights", "Dice", "focal", "Tversky", "fire-centred crops"]
        a7 = (studies / "A7_robustness" / "comparison_table.md").read_text(encoding="utf-8")
        assert "under smoke 0.6" in a7 and "mean recall (clean + corrupted)" in a7
        assert "Selection rule" in (studies / "A3_loss_recall" / "comparison_table.md").read_text(encoding="utf-8")
        assert "recall target 0.90" in (studies / "A9_threshold" / "comparison_table.md").read_text(encoding="utf-8")

        trained = len(list(root.glob("L_*/train_done.json")))  # rerunning a finished study retrains nothing
        run_script("ablations/run_study.py", "A3", *base, "--quick")
        assert len(list(root.glob("L_*/train_done.json"))) == trained

        run_script("ablations/final.py", "--config", str(config), "--split", "canopy", "--study-split", "canopy")
        master = (studies / "MASTER_COMPARISON.md").read_text(encoding="utf-8")
        assert "the recall climb" in master and "Final runs" in master and "| A1 |" in master and "| A8 |" in master
        final = read_json(studies / "ladder_state.json")["final"]
        assert {r["role"] for r in final["runs"]} == {"baseline", "final"} and all(r["ok"] for r in final["runs"])
        best = next(r for r in final["runs"] if r["role"] == "final")
        assert any((root / best["run_name"] / "evaluation" / "test" / "predictions").glob("*/labels.png"))
        if final["threshold"] is not None:
            assert (root / best["run_name"] / "evaluation" / "test_recall_threshold" / "metrics.json").exists()
        assert not (root / "ablation_errors.csv").exists(), (root / "ablation_errors.csv").read_text()
        assert "Next:" in capsys.readouterr().out
    finally:
        if created:
            created.unlink()
