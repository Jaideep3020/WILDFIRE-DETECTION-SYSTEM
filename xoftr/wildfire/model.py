"""Official CMX MiT-B0 modules, with an explicit optional reliability-gating extension."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from vendor.cmx.encoders.dual_segformer import mit_b0, mit_b2
from vendor.cmx.decoders.MLPDecoder import DecoderHead

BACKBONE_SPECS = {"mit_b0": (mit_b0, [32, 64, 160, 256]), "mit_b2": (mit_b2, [64, 128, 320, 512])}


class WildfireCMX(nn.Module):
    """Modes: rgb (RGB only), thermal (thermal only), early (7-channel input stacking),
    cmx (official CMX fusion), cmx_gated (CMX + validity/reliability gating)."""

    def __init__(self, cfg, initialize_pretrained=True):
        super().__init__()
        self.mode = cfg["model"]["name"]
        builder, channels = BACKBONE_SPECS[cfg["model"]["backbone"]]
        self.backbone = builder()
        self.decoder = DecoderHead(in_channels=channels, num_classes=5,
                                   embed_dim=cfg["model"]["decoder_dim"], norm_layer=nn.BatchNorm2d)
        if self.mode == "early":
            # RGB(3) + thermal(3) + validity(1) stacked at the input of a single encoder.
            self.early_embed = nn.Conv2d(7, channels[0], kernel_size=7, stride=4, padding=3)
        if initialize_pretrained and cfg["model"]["pretrained"]:
            self.load_imagenet(cfg["model"]["pretrained_file"])
            if self.mode == "early":
                with torch.no_grad():
                    source = self.backbone.patch_embed1.proj
                    self.early_embed.weight.zero_()
                    self.early_embed.weight[:, :3] = source.weight
                    self.early_embed.weight[:, 3:6] = 0.1 * source.weight
                    self.early_embed.bias.copy_(source.bias)

    def load_imagenet(self, path):
        if not Path(path).exists():
            raise FileNotFoundError(f"MiT ImageNet weights missing: {path}; run bootstrap.py")
        source = torch.load(path, map_location="cpu", weights_only=True)
        source = source.get("state_dict", source)
        own = self.backbone.state_dict()
        mapped = {}
        for key, value in source.items():
            if key in own and own[key].shape == value.shape:
                mapped[key] = value
                extra = "extra_" + key
                if extra in own:
                    mapped[extra] = value
        expected = {k for k in own if not k.startswith(("FRMs.", "FFMs."))}
        missing = expected - set(mapped)
        if missing:
            raise RuntimeError(f"Incomplete pretrained backbone mapping ({len(missing)} missing): {sorted(missing)[:8]}")
        self.backbone.load_state_dict(mapped, strict=False)

    def forward(self, rgb, ir, valid, reliability):
        if self.mode == "cmx":
            # Standard CMX modules with masked input; no claimed reliability-aware feature fallback.
            features = self.backbone(rgb, ir * valid)
        elif self.mode == "rgb":
            features = self.single_stream(rgb)
        elif self.mode == "thermal":
            features = self.single_stream(ir * valid, prefix="extra_")
        elif self.mode == "early":
            features = self.single_stream(None, stacked=torch.cat([rgb, ir * valid, valid], dim=1))
        else:
            features = self.gated_features(rgb, ir, valid, reliability)
        logits = self.decoder(features)
        return F.interpolate(logits, size=rgb.shape[-2:], mode="bilinear", align_corners=False)

    def single_stream(self, x, prefix="", stacked=None):
        outputs = []
        for stage in range(1, 5):
            embed = getattr(self.backbone, f"{prefix}patch_embed{stage}")
            if stage == 1 and stacked is not None:
                x = self.early_embed(stacked)
                b, _, h, w = x.shape
                tokens = embed.norm(x.flatten(2).transpose(1, 2))
            else:
                b = x.shape[0]
                tokens, h, w = embed(x)
            for block in getattr(self.backbone, f"{prefix}block{stage}"):
                tokens = block(tokens, h, w)
            x = getattr(self.backbone, f"{prefix}norm{stage}")(tokens).transpose(1, 2).reshape(b, -1, h, w)
            outputs.append(x)
        return outputs

    def gated_features(self, rgb, ir, valid, reliability):
        gate = valid * reliability.reshape(-1, 1, 1, 1).clamp(0, 1)
        if self.mode == "rgb":
            gate = torch.zeros_like(gate)
        # Mask before any attention so invalid thermal pixels cannot become evidence.
        ir = ir * gate
        outputs = []
        for stage in range(1, 5):
            b = rgb.shape[0]
            rgb_tokens, h, w = getattr(self.backbone, f"patch_embed{stage}")(rgb)
            for block in getattr(self.backbone, f"block{stage}"):
                rgb_tokens = block(rgb_tokens, h, w)
            rgb = getattr(self.backbone, f"norm{stage}")(rgb_tokens).transpose(1, 2).reshape(b, -1, h, w)
            if self.mode == "rgb":
                outputs.append(rgb)
                continue
            ir_tokens, _, _ = getattr(self.backbone, f"extra_patch_embed{stage}")(ir)
            for block in getattr(self.backbone, f"extra_block{stage}"):
                ir_tokens = block(ir_tokens, h, w)
            ir = getattr(self.backbone, f"extra_norm{stage}")(ir_tokens).transpose(1, 2).reshape(b, -1, h, w)
            stage_gate = F.interpolate(gate, size=(h, w), mode="area")
            ir = ir * stage_gate
            base_rgb = rgb
            rect_rgb, rect_ir = self.backbone.FRMs[stage-1](rgb, ir)
            rgb = base_rgb + stage_gate * (rect_rgb - base_rgb)
            ir = rect_ir * stage_gate
            fused = self.backbone.FFMs[stage-1](rgb, ir)
            outputs.append(base_rgb + stage_gate * (fused - base_rgb))
        return outputs


def segmentation_loss(logits, target, class_weights, dice_weight, loss="ce", focal_gamma=2.0,
                      tversky_weight=0.0, tversky_alpha=0.3, tversky_beta=0.7):
    """Pixel loss + optional Dice and Tversky terms.

    loss: "ce" (cross-entropy) or "focal" (cross-entropy scaled by (1-p_true)^gamma, focuses on hard pixels).
    class_weights: tensor or None (None = unweighted).
    Tversky is computed on the two fire classes (Active, Smoldering); tversky_beta > tversky_alpha
    penalises missed fire (false negatives) more than false alarms, which favours recall.
    """
    valid = target != 255
    if not valid.any():
        return logits.sum() * 0
    if loss == "focal":
        log_p = F.log_softmax(logits, 1)
        safe = target.masked_fill(~valid, 0)
        log_pt = log_p.gather(1, safe[:, None])[:, 0]
        weight = class_weights[safe] if class_weights is not None else torch.ones_like(log_pt)
        weight = weight * valid
        term = -weight * (1 - log_pt.exp()).pow(focal_gamma) * log_pt
        pixel = term.sum() / weight.sum().clamp_min(1e-6)
    else:
        pixel = F.cross_entropy(logits, target, weight=class_weights, ignore_index=255)
    total = pixel
    if dice_weight or tversky_weight:
        probabilities = logits.softmax(1)
        onehot = F.one_hot(target.masked_fill(~valid, 0), 5).permute(0, 3, 1, 2).float()
        mask = valid[:, None]
        tp = (probabilities * onehot * mask).sum((0, 2, 3))
        if dice_weight:
            denom = ((probabilities + onehot) * mask).sum((0, 2, 3))
            dice = (2 * tp + 1e-6) / (denom + 1e-6)
            total = total + dice_weight * (1 - dice.mean())
        if tversky_weight:
            fp = (probabilities * (1 - onehot) * mask).sum((0, 2, 3))
            fn = ((1 - probabilities) * onehot * mask).sum((0, 2, 3))
            tversky = (tp + 1e-6) / (tp + tversky_alpha * fp + tversky_beta * fn + 1e-6)
            total = total + tversky_weight * (1 - tversky[:2].mean())
    return total
