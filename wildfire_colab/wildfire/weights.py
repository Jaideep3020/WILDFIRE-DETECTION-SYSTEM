"""Fetch and convert ImageNet MiT encoder weights (Hugging Face -> CMX/SegFormer names)."""
from __future__ import annotations

from pathlib import Path

import torch

from .common import PROJECT, file_sha, write_json


def convert_hf_mit(state):
    source = {}
    for k, v in state.items():
        if k.startswith("segformer."):
            k = k[len("segformer."):]
        if k.startswith("encoder."):
            source[k[len("encoder."):]] = v
    converted = {}
    names = {
        "layer_norm_1": "norm1", "layer_norm_2": "norm2",
        "attention.self.query": "attn.q", "attention.output.dense": "attn.proj",
        "attention.self.sr": "attn.sr", "attention.self.layer_norm": "attn.norm",
        "mlp.dense1": "mlp.fc1", "mlp.dwconv.dwconv": "mlp.dwconv.dwconv", "mlp.dense2": "mlp.fc2",
    }
    for stage in range(4):
        s = stage + 1
        for part, outpart in [("proj", "proj"), ("layer_norm", "norm")]:
            for suffix in ("weight", "bias"):
                converted[f"patch_embed{s}.{outpart}.{suffix}"] = source[f"patch_embeddings.{stage}.{part}.{suffix}"]
        for suffix in ("weight", "bias"):
            converted[f"norm{s}.{suffix}"] = source[f"layer_norm.{stage}.{suffix}"]
        block = 0
        while f"block.{stage}.{block}.layer_norm_1.weight" in source:
            p, q = f"block.{stage}.{block}.", f"block{s}.{block}."
            for old, new in names.items():
                for suffix in ("weight", "bias"):
                    key = p + old + "." + suffix
                    if key in source:
                        converted[q + new + "." + suffix] = source[key]
            for suffix in ("weight", "bias"):
                converted[q + "attn.kv." + suffix] = torch.cat([
                    source[p + "attention.self.key." + suffix], source[p + "attention.self.value." + suffix]], dim=0)
            block += 1
    return converted


def ensure_mit_weights(backbone):
    """Return the converted weight file for mit_b0 / mit_b2, downloading it once if needed."""
    destination = PROJECT / "weights" / f"{backbone}_imagenet.pth"
    if destination.exists():
        return destination
    from huggingface_hub import HfApi, hf_hub_download
    repo = "nvidia/" + backbone.replace("_", "-")
    revision = HfApi().model_info(repo).sha
    path = hf_hub_download(repo, filename="pytorch_model.bin", revision=revision)
    source = torch.load(path, map_location="cpu", weights_only=True)
    destination.parent.mkdir(exist_ok=True)
    torch.save(convert_hf_mit(source), destination)
    write_json(destination.with_name(f"{backbone}_provenance.json"), {"repo": repo, "revision": revision,
               "source_sha256": file_sha(path), "converted_sha256": file_sha(destination)})
    print(f"Downloaded and converted {repo} -> {destination}")
    return destination
