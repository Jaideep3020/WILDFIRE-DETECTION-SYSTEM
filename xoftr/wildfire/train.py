from __future__ import annotations

import csv
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .common import atomic_torch_save, read_json, run_dir, seed_all, select_device, write_json
from .dataset import TrainingDataset, load_cached
from .inference import predict_tiled
from .metrics import confusion_matrix, summarize
from .model import WildfireCMX, focal_tversky_loss, segmentation_loss


def worker_seed(worker_id):
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)
    random.seed(seed)


def class_weights(records):
    counts = np.sum([r["class_counts"] for r in records if r["split"] == "train"], axis=0).astype(float)
    freq = counts / counts.sum()
    weights = 1 / np.sqrt(np.maximum(freq, 1e-4))
    weights = np.clip(weights / weights.mean(), 0.2, 5.0)
    return torch.tensor(weights, dtype=torch.float32)


def selection_score(val, training):
    """Score used to keep the best checkpoint and for early stopping.

    training.select_metric:
      "mIoU"          (default) mean IoU over the five classes, the original recipe;
      "active_recall" Active-fire recall, provided Active precision reaches training.min_active_precision.
                      An epoch below the precision floor always ranks under every epoch above it (score - 1),
                      so a model cannot win by painting the whole image as fire.
    """
    metric = training.get("select_metric", "mIoU")
    if metric == "mIoU":
        return val["mIoU"]
    active = val["per_class"]["active"]
    recall, precision = active["recall"], active["precision"]
    if recall is None:
        raise RuntimeError("Validation has no Active-fire pixels; cannot select the checkpoint by Active recall")
    floor = training.get("min_active_precision", 0.3)
    return recall if (precision or 0.0) >= floor else recall - 1.0


DICE_CUT = 0.3   # opacity above which a pixel counts as "smoke" for the Dice term (same cut as the smoke-map IoU)


def visibility_loss(aux, smoke, mask=None, dice_weight=0.0):
    """BCE between the predicted smoke opacity (cmx_vis visibility head, 1/4 resolution) and the exact opacity of the
    synthetic training smoke (area-downsampled; 0 where no smoke was added). mask (B,1,H,W): 1 = supervise, 0 = skip
    (pixels that probably hold real smoke, see TrainingDataset); a 1/4-resolution cell is supervised when most of it
    is. None for models without the head.

    dice_weight > 0 adds a soft Dice term (1 - 2*sum(p*b) / (sum(p) + sum(b))) on the same pixels, where b is the
    BINARISED target (opacity > DICE_CUT): Dice only teaches WHERE the smoke is, while BCE alone sets HOW DENSE it is.
    (Dice on the soft opacity itself would push predictions above the exact opacity and toward 0/1, breaking the
    calibration the gates rely on.) Per sample, averaged over the samples whose smoke covers at least 1% of the
    supervised cells: BCE alone lets the head score well by predicting little smoke everywhere, Dice is driven by the
    smoke region; smoke-free samples get BCE only, since Dice with an empty target would punish any small
    prediction and fight the dark-channel prior of the context head on clear images."""
    logits = (aux or {}).get("opacity_logits")
    if logits is None or smoke is None:
        return None
    target = F.interpolate(smoke.float(), size=logits.shape[-2:], mode="area").clamp(0, 1)
    loss = F.binary_cross_entropy_with_logits(logits.float(), target, reduction="none")
    if mask is None:
        weight = torch.ones_like(target)
    else:
        weight = (F.interpolate(mask.float(), size=logits.shape[-2:], mode="area") > 0.5).float()
    total = (loss * weight).sum() / weight.sum().clamp(min=1.0)
    if dice_weight > 0:
        p = (torch.sigmoid(logits.float()) * weight).flatten(1)
        b = ((target > DICE_CUT).float() * weight).flatten(1)
        smoky = b.sum(1) >= 0.01 * weight.flatten(1).sum(1).clamp(min=1.0)
        if smoky.any():
            dice = (2 * (p * b).sum(1) + 1.0) / (p.sum(1) + b.sum(1) + 1.0)
            total = total + dice_weight * (1 - dice[smoky]).mean()
    return total


def thermal_aux_loss(aux, target, valid, class_weights, dice_weight):
    """Segmentation loss of the thermal auxiliary head (cmx_vis, training.thermal_aux_weight > 0), at 1/4 resolution,
    inside the thermal view only (valid > 0.5; elsewhere the thermal stream has nothing to see). None without the
    head or when no crop of the batch has thermal."""
    logits = (aux or {}).get("thermal_logits")
    if logits is None:
        return None
    small = F.interpolate(target[:, None].float(), size=logits.shape[-2:], mode="nearest")[:, 0].long()
    inside = F.interpolate(valid.float(), size=logits.shape[-2:], mode="area")[:, 0] > 0.5
    small = small.masked_fill(~inside, 255)
    return segmentation_loss(logits.float(), small, class_weights, dice_weight)


def parameter_groups(model, training):
    """One AdamW group, or two with training.gate_lr_mult: the gates' opacity scalars (rho) at lr x mult and no weight
    decay (PLAN_V3 change 4: at the base lr a scalar can move only ~0.2 over a whole run)."""
    mult = training.get("gate_lr_mult")
    scalars = [p for n, p in model.named_parameters() if n.startswith("gate_heads.") and n.endswith(".rho")]
    if not mult or not scalars:
        return model.parameters()
    ids = {id(p) for p in scalars}
    return [{"params": [p for p in model.parameters() if id(p) not in ids]},
            {"params": scalars, "lr": training["learning_rate"] * mult, "weight_decay": 0.0}]


def validate(model, records, cfg, device):
    cm = np.zeros((5, 5), np.int64)
    for record in tqdm([r for r in records if r["split"] == "val"], desc="Validate", leave=False):
        data = load_cached(record)
        pred = predict_tiled(model, data, cfg, device).argmax(0)
        cm += confusion_matrix(data["label"], pred)
    result = summarize(cm)
    result["resolution"] = "working image grid; final evaluation scores original label grid"
    return result


def train(cfg, records, resume=False):
    seed_all(cfg["seed"])
    device = select_device(cfg)
    torch.set_grad_enabled(True)
    output = run_dir(cfg)
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / "config.json"
    if config_path.exists() and read_json(config_path) != cfg:
        raise ValueError("Run directory has a different configuration; choose a new run_name")
    if (output / "last.pt").exists() and not resume:
        raise FileExistsError("Run already has a checkpoint; use --resume or a different run_name")
    write_json(config_path, cfg)
    fingerprint = [{"id": r["id"], "cache_signature": Path(r["cache"]).parent.name, "split": r["split"]} for r in records]
    manifest_path = output / "data_manifest.json"
    if resume and manifest_path.exists() and read_json(manifest_path) != fingerprint:
        raise ValueError("Prepared data changed since this run; use a new run_name")
    write_json(manifest_path, fingerprint)
    dataset = TrainingDataset(records, cfg)
    generator = torch.Generator().manual_seed(cfg["seed"])
    loader = DataLoader(dataset, batch_size=cfg["training"]["batch_size"], shuffle=True,
                        num_workers=cfg["data"]["num_workers"], pin_memory=device.type == "cuda",
                        worker_init_fn=worker_seed, generator=generator, persistent_workers=False)
    model = WildfireCMX(cfg, initialize_pretrained=not resume).to(device)
    optimizer = torch.optim.AdamW(parameter_groups(model, cfg["training"]), lr=cfg["training"]["learning_rate"],
                                 weight_decay=cfg["training"]["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["training"]["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and cfg["training"]["amp"])
    t = cfg["training"]
    # training.ema_decay: an exponential moving average of the weights (buffers included) is what gets validated
    # and saved as best.pt; it smooths the epoch-to-epoch noise that checkpoint selection on a small validation
    # set is sensitive to. last.pt keeps both the raw weights (to continue training) and the average.
    ema = None
    if t.get("ema_decay"):
        from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
        ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(t["ema_decay"]), use_buffers=True)
    weights = class_weights(records).to(device) if t.get("class_weights", True) else None
    select_metric = t.get("select_metric", "mIoU")
    start, best, stale, history, best_epoch = 0, -float("inf"), 0, [], None
    if resume:
        # Only resume checkpoints generated by this pipeline (contains optimizer/RNG state).
        state = torch.load(output / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start, stale, history = state["epoch"] + 1, state["stale"], state["history"]
        best = state.get("best_score", state.get("best_mIoU"))   # older checkpoints only stored best_mIoU
        best_epoch = state.get("best_epoch")
        if ema is not None:
            if "ema" not in state:
                raise ValueError("Resuming with training.ema_decay but last.pt has no weight average")
            ema.load_state_dict(state["ema"])
        torch.set_rng_state(state["torch_rng"])
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        generator.set_state(state["loader_rng"])
        if device.type == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    patience = cfg["training"]["early_stopping_patience"]
    for epoch in range(start, cfg["training"]["epochs"]):
        if stale >= patience:
            break  # resumed a run that had already stopped early
        model.train()
        total, samples, visibility_total, thermal_aux_total = 0.0, 0, 0.0, 0.0
        for batch in tqdm(loader, desc=f"Epoch {epoch+1}/{cfg['training']['epochs']}"):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=scaler.is_enabled()):
                logits, aux = model(batch["rgb"], batch["ir"], batch["valid"], batch["reliability"],
                                    haze=batch.get("haze"), return_aux=True)
                loss = segmentation_loss(logits.float(), batch["target"], weights, t["dice_weight"])
                if t.get("active_tversky_weight", 0.0) > 0:   # recall-weighted term on Active (class 0)
                    loss = loss + t["active_tversky_weight"] * focal_tversky_loss(
                        logits.float(), batch["target"], 0, t.get("tversky_alpha", 0.7), t.get("tversky_beta", 0.3))
                visibility = visibility_loss(aux, batch.get("smoke"), batch.get("smoke_mask"),
                                             t.get("visibility_dice", 0.0))
                if visibility is not None and t.get("visibility_weight", 0.0) > 0:
                    loss = loss + t["visibility_weight"] * visibility
                thermal_aux = thermal_aux_loss(aux, batch["target"], batch["valid"], weights, t["dice_weight"])
                if thermal_aux is not None:
                    loss = loss + t["thermal_aux_weight"] * thermal_aux
                    thermal_aux_total += float(thermal_aux.detach()) * len(batch["rgb"])
            if visibility is not None:
                visibility_total += float(visibility.detach()) * len(batch["rgb"])
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss; inspect inputs and configuration")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["gradient_clip"])
            scaler.step(optimizer)
            scaler.update()
            if ema is not None:
                ema.update_parameters(model)
            total += float(loss.detach()) * len(batch["rgb"])
            samples += len(batch["rgb"])
        scored = ema.module if ema is not None else model   # the weights that are validated and kept
        val = validate(scored, records, cfg, device)
        if val["mIoU"] is None:
            raise RuntimeError("Validation produced no valid pixels")
        score = selection_score(val, t)
        improved = score > best
        stale = 0 if improved else stale + 1
        if improved:
            best, best_epoch = score, epoch + 1
        active, smoldering = val["per_class"]["active"], val["per_class"]["smoldering"]
        row = {"epoch": epoch+1, "train_loss": total / samples,
               "val_mIoU": val["mIoU"], "val_macro_F1": val["macro_F1"],
               "val_active_recall": active["recall"], "val_active_precision": active["precision"],
               "val_active_IoU": active["IoU"], "val_smoldering_recall": smoldering["recall"],
               "selection_score": score, "lr": optimizer.param_groups[0]["lr"],
               "train_visibility_loss": visibility_total / samples if visibility_total else None}
        if t.get("thermal_aux_weight", 0.0) > 0:   # Phase 2 fields, only for runs that use them
            row["train_thermal_aux_loss"] = thermal_aux_total / samples
        for stage, gate in enumerate(getattr(model, "gate_heads", [])):
            if gate.opacity_term:
                row[f"gate_kappa_{stage+1}"] = float(gate.kappa.detach())
        history.append(row)
        scheduler.step()
        state = {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "config": cfg,
                 "best_score": best, "best_epoch": best_epoch, "select_metric": select_metric,
                 "stale": stale, "history": history,
                 "torch_rng": torch.get_rng_state(), "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
                 "loader_rng": generator.get_state(),
                 "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None}
        if ema is not None:
            state["ema"] = ema.state_dict()
        atomic_torch_save(state, output / "last.pt")
        if improved:
            atomic_torch_save({"model": scored.state_dict(), "config": cfg, "epoch": epoch, "val_metrics": val,
                               "weights": "ema" if ema is not None else "raw"}, output / "best.pt")
        write_json(output / "history.json", history)
        write_json(output / "last_validation.json", val)
        with (output / "history.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        print(f"epoch={epoch+1} loss={total/samples:.4f} val_mIoU={val['mIoU']:.4f} "
              f"val_active_recall={active['recall'] or 0:.4f} {select_metric}_score={score:.4f} best={best:.4f}")
        if stale >= cfg["training"]["early_stopping_patience"]:
            print(f"Early stopping on validation {select_metric}")
            break
    write_json(output / "train_done.json", {
        "epochs_completed": len(history), "selected_by": select_metric, "best_epoch": best_epoch,
        "best_score": best if best_epoch is not None else None,
        "min_active_precision": t.get("min_active_precision", 0.3) if select_metric == "active_recall" else None,
        "best_val_mIoU": max((h["val_mIoU"] for h in history), default=None)})
    return output / "best.pt"
