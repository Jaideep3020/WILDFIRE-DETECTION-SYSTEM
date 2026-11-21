"""Official CMX MiT-B0 modules, with an explicit optional reliability-gating extension."""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from vendor.cmx.encoders.dual_segformer import mit_b0, mit_b2
from vendor.cmx.decoders.MLPDecoder import DecoderHead

BACKBONE_SPECS = {"mit_b0": (mit_b0, [32, 64, 160, 256]), "mit_b2": (mit_b2, [64, 128, 320, 512])}
_MEAN = (0.485, 0.456, 0.406)   # ImageNet normalisation used by dataset.image_tensor
_STD = (0.229, 0.224, 0.225)


def haze_map(rgb, patch=15):
    """Dark-channel-prior haze estimate in [0, 1] from a normalised RGB batch (B,3,H,W) -> (B,1,H,W).

    In a clear outdoor image the darkest colour channel in a small patch is near 0; smoke and haze lift it toward the
    airlight, so the dark channel approximates 1 - transmission (He et al., dark channel prior; airlight taken as
    white). No learned parameters and no gradient. Bright flames also raise it, which only asks for more thermal there.
    """
    with torch.no_grad():
        mean = rgb.new_tensor(_MEAN).view(1, 3, 1, 1)
        std = rgb.new_tensor(_STD).view(1, 3, 1, 1)
        raw = (rgb * std + mean).clamp(0, 1)
        dark = raw.min(dim=1, keepdim=True).values
        dark = -F.max_pool2d(-dark, kernel_size=patch, stride=1, padding=patch // 2)   # min filter
        return dark.clamp(0, 1)


class VisibilityHead(nn.Module):
    """Predicts the smoke opacity of every pixel (cmx_vis), at 1/4 resolution, as logits.

    Input: the stage-1 RGB features plus the dark-channel haze cue of the raw RGB. During training it is supervised
    with the EXACT opacity map of the synthetic smoke (training.visibility_weight > 0), so it learns to say where RGB
    is hidden; the gates then use its prediction. With weight 0 it is a free latent trained only through segmentation.
    """

    def __init__(self, channels, hidden=32):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(channels + 1, hidden, kernel_size=3, padding=1), nn.ReLU(inplace=True),
                                 nn.Conv2d(hidden, hidden, kernel_size=3, padding=1), nn.ReLU(inplace=True),
                                 nn.Conv2d(hidden, 1, kernel_size=1))
        nn.init.constant_(self.net[-1].bias, -2.0)   # starts by predicting little smoke (sigmoid -2 = 0.12)

    def forward(self, features, haze):
        return self.net(torch.cat([features, haze], dim=1))


class ContextVisibilityHead(nn.Module):
    """Wider-context smoke-opacity head (cmx_vis, model.visibility_head = "context").

    Smoke is a broad, low-frequency veil, so a pixel's opacity is judged from a large neighbourhood: a 3x3 stem,
    three dilated residual blocks (dilation 2, 4, 8: about 120 input pixels of context at 1/4 resolution) and an
    image-level branch (global average, broadcast back). Inputs: stage-1 RGB features, the haze cue and a smoothed
    haze cue (9x9 mean at 1/4 resolution). GroupNorm, since training batches are small. Same interface and output
    as VisibilityHead (logits at 1/4 resolution).

    Dark-channel prior path: the output is prior + correction, where prior = scale x (smoothed haze - offset)
    (learnable scale 8 and offset 0.35 at the start: sigmoid gives ~0.06 on a clear scene and ~0.9 under dense haze)
    and the correction from the features starts at exactly zero. F0 showed why: the v1 head ignored the haze cue and
    found 6% of the unseen test smoke, while the dark channel alone found 93%. The head now starts from the physical
    cue and learns where it is wrong (bright flames and sky also raise the dark channel)."""

    def __init__(self, channels, hidden=64, dilations=(2, 4, 8)):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(channels + 2, hidden, kernel_size=3, padding=1),
                                  nn.GroupNorm(8, hidden), nn.ReLU(inplace=True))
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Conv2d(hidden, hidden, kernel_size=3, padding=d, dilation=d),
                          nn.GroupNorm(8, hidden), nn.ReLU(inplace=True)) for d in dilations)
        self.image_level = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(hidden, hidden, kernel_size=1),
                                         nn.ReLU(inplace=True))
        self.out = nn.Conv2d(hidden, 1, kernel_size=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.prior_scale = nn.Parameter(torch.tensor(8.0))
        self.prior_offset = nn.Parameter(torch.tensor(0.35))

    def forward(self, features, haze):
        smooth = F.avg_pool2d(haze, kernel_size=9, stride=1, padding=4, count_include_pad=False)
        x = self.stem(torch.cat([features, haze, smooth], dim=1))
        for block in self.blocks:
            x = x + block(x)
        x = x + self.image_level(x)
        prior = self.prior_scale * (smooth - self.prior_offset)
        return prior + self.out(x)


VISIBILITY_HEADS = {"light": VisibilityHead, "context": ContextVisibilityHead}


class VisibilityGate(nn.Module):
    """Per-pixel weight of the thermal branch at one encoder stage (cmx_vis).

    Inputs: RGB features, thermal features, the predicted smoke opacity (VisibilityHead) and the alignment trust
    (valid mask x reliability), all at the stage resolution. Output: alignment_trust x sigmoid(small conv net) in
    [0, 1]. The last layer starts at zero weights and bias 2 (sigmoid 0.88), so training starts close to the
    alignment-only gated CMX and learns from there when to lean on thermal (for example where smoke hides RGB).
    Thermal is never used where alignment is invalid.
    """

    def __init__(self, channels, hidden=32, opacity_term=False):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(2 * channels + 2, hidden, kernel_size=1), nn.ReLU(inplace=True),
                                 nn.Conv2d(hidden, 1, kernel_size=3, padding=1))
        nn.init.constant_(self.net[-1].bias, 2.0)
        self.opacity_term = opacity_term
        if opacity_term:
            # model.gate_opacity_term (PLAN_V3 change 4): z = net(...) + kappa * (opacity - 0.5), kappa = softplus(rho)
            # >= 0, starting at kappa = 1 (a weak prior: more thermal where smoke hides RGB). The last conv starts at
            # small random weights instead of zeros, so its first layer gets a gradient from the start.
            nn.init.normal_(self.net[-1].weight, 0.0, 1e-2)
            self.rho = nn.Parameter(torch.tensor(math.log(math.e - 1.0)))
        else:
            nn.init.zeros_(self.net[-1].weight)

    @property
    def kappa(self):
        return F.softplus(self.rho) if self.opacity_term else None

    def forward(self, rgb, ir, haze, trust):
        z = self.net(torch.cat([rgb, ir, haze, trust], dim=1))
        if self.opacity_term:
            z = z + self.kappa * (haze - 0.5)
        return trust * torch.sigmoid(z)


class ThermalAuxHead(nn.Module):
    """Auxiliary 5-class head on the THERMAL stream alone (cmx_vis, training.thermal_aux_weight > 0).

    Each stage's thermal features (before gating) -> 1x1 conv to `dim`, upsampled to 1/4 resolution and summed, ReLU,
    1x1 conv to 5 classes. Trained inside the thermal view only, so the thermal encoder has to find fire evidence by
    itself instead of leaning on the RGB stream (the gate test found thermal alone adds almost nothing through v2)."""

    def __init__(self, channels, dim=64):
        super().__init__()
        self.proj = nn.ModuleList(nn.Conv2d(c, dim, kernel_size=1) for c in channels)
        self.out = nn.Conv2d(dim, 5, kernel_size=1)

    def forward(self, features):
        size = features[0].shape[-2:]
        x = sum(F.interpolate(p(f), size=size, mode="bilinear", align_corners=False)
                for p, f in zip(self.proj, features))
        return self.out(F.relu(x))


class WildfireCMX(nn.Module):
    """Modes: rgb (RGB only), thermal (thermal only), early (7-channel input stacking),
    cmx (official CMX fusion), cmx_gated (CMX + validity/reliability gating),
    cmx_vis (CMX + per-pixel visibility- and alignment-aware gating, see VisibilityGate)."""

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
        if self.mode == "cmx_vis":
            self.visibility_head = VISIBILITY_HEADS[cfg["model"].get("visibility_head", "light")](channels[0])
            self.gate_heads = nn.ModuleList(
                VisibilityGate(c, opacity_term=cfg["model"].get("gate_opacity_term", False)) for c in channels)
            if cfg["training"].get("thermal_aux_weight", 0.0) > 0:
                self.thermal_aux = ThermalAuxHead(channels)
        # model.fusion_feedforward = false (PLAN_V3 change 3): the next RGB stage receives the plain RGB features, so
        # thermal reaches the output only through base + gate * (fused - base) and cannot spread outside its view.
        self.fusion_feedforward = cfg["model"].get("fusion_feedforward", True)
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

    def forward(self, rgb, ir, valid, reliability, haze=None, return_aux=False):
        """haze: (B,1,H,W) dark-channel cue of the RAW RGB (cmx_vis; computed from `rgb` when not given).
        return_aux: also return {"opacity_logits": (B,1,H/4,W/4) or None, "gates": [per-stage gate maps],
        "thermal_logits": (B,5,H/4,W/4) or None (thermal auxiliary head)}."""
        aux = {"opacity_logits": None, "gates": [], "thermal_logits": None}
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
            features = self.gated_features(rgb, ir, valid, reliability, haze, aux)
        logits = self.decoder(features)
        logits = F.interpolate(logits, size=rgb.shape[-2:], mode="bilinear", align_corners=False)
        return (logits, aux) if return_aux else logits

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

    def gated_features(self, rgb, ir, valid, reliability, haze=None, aux=None):
        gate = valid * reliability.reshape(-1, 1, 1, 1).clamp(0, 1)
        if self.mode == "rgb":
            gate = torch.zeros_like(gate)
        visibility = self.mode == "cmx_vis"
        if visibility and haze is None:
            haze = haze_map(rgb)
        aux = {} if aux is None else aux
        opacity = None
        # Mask before any attention so invalid thermal pixels cannot become evidence.
        ir = ir * gate
        outputs, thermal_features = [], []
        for stage in range(1, 5):
            b = rgb.shape[0]
            rgb_tokens, h, w = getattr(self.backbone, f"patch_embed{stage}")(rgb)
            for block in getattr(self.backbone, f"block{stage}"):
                rgb_tokens = block(rgb_tokens, h, w)
            rgb = getattr(self.backbone, f"norm{stage}")(rgb_tokens).transpose(1, 2).reshape(b, -1, h, w)
            if self.mode == "rgb":
                outputs.append(rgb)
                continue
            if visibility and stage == 1:   # where is RGB hidden by smoke? (supervised in train.py)
                logits = self.visibility_head(rgb, F.interpolate(haze.to(rgb.dtype), size=(h, w), mode="area"))
                aux["opacity_logits"] = logits
                opacity = torch.sigmoid(logits)
            ir_tokens, _, _ = getattr(self.backbone, f"extra_patch_embed{stage}")(ir)
            for block in getattr(self.backbone, f"extra_block{stage}"):
                ir_tokens = block(ir_tokens, h, w)
            ir = getattr(self.backbone, f"extra_norm{stage}")(ir_tokens).transpose(1, 2).reshape(b, -1, h, w)
            thermal_features.append(ir)
            stage_gate = F.interpolate(gate, size=(h, w), mode="area")
            if visibility:   # cmx_vis: per-pixel weight from predicted smoke opacity + alignment trust
                stage_gate = self.gate_heads[stage-1](rgb, ir * stage_gate,
                                                      F.interpolate(opacity, size=(h, w), mode="area"), stage_gate)
                aux.setdefault("gates", []).append(stage_gate)
            ir = ir * stage_gate
            base_rgb = rgb
            rect_rgb, rect_ir = self.backbone.FRMs[stage-1](rgb, ir)
            mixed_rgb = base_rgb + stage_gate * (rect_rgb - base_rgb)
            ir = rect_ir * stage_gate
            fused = self.backbone.FFMs[stage-1](mixed_rgb, ir)
            outputs.append(base_rgb + stage_gate * (fused - base_rgb))
            rgb = mixed_rgb if self.fusion_feedforward else base_rgb
        if hasattr(self, "thermal_aux") and len(thermal_features) == 4:
            aux["thermal_logits"] = self.thermal_aux(thermal_features)
        return outputs


def focal_tversky_loss(logits, target, cls=0, alpha=0.7, beta=0.3, gamma=4 / 3):
    """Focal-Tversky loss for one class (Abraham & Khan, 2019): (1 - TI)^(1/gamma), with the Tversky index
    TI = TP / (TP + alpha*FN + beta*FP) on soft predictions over the labelled pixels of the batch. alpha > beta
    weights missed pixels more than false alarms, i.e. favours recall. A batch with no pixel of the class that
    predicts none scores 0 (the +1 smoothing makes TI = 1)."""
    valid = (target != 255).float()
    p = logits.softmax(1)[:, cls] * valid
    g = (target == cls).float() * valid
    tp, fn, fp = (p * g).sum(), ((1 - p) * g).sum(), (p * (1 - g)).sum()
    ti = (tp + 1.0) / (tp + alpha * fn + beta * fp + 1.0)
    return (1 - ti).clamp(min=1e-6) ** (1 / gamma)


def segmentation_loss(logits, target, class_weights, dice_weight):
    valid = target != 255
    if not valid.any():
        return logits.sum() * 0
    ce = F.cross_entropy(logits, target, weight=class_weights, ignore_index=255)
    probabilities = logits.softmax(1)
    onehot = F.one_hot(target.masked_fill(~valid, 0), 5).permute(0, 3, 1, 2).float()
    mask = valid[:, None]
    intersection = (probabilities * onehot * mask).sum((0, 2, 3))
    denom = ((probabilities + onehot) * mask).sum((0, 2, 3))
    dice = (2 * intersection + 1e-6) / (denom + 1e-6)
    return ce + dice_weight * (1 - dice.mean())
