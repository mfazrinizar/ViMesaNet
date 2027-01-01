# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""The released ImageNet backbones of ViMesaNet-T, -S and -B load strictly and give the reference features bit for
bit; the S backbone folded to one channel (the ViMesaNet-S-IC initialisation) too; and a seeded ViMesaNet-S-IC build
reproduces the reference build's initial weights before and after the trunk is loaded."""
from __future__ import annotations

import hashlib
import json

import golden as G
import inputs
import pytest
import torch

from vimesanet.models import build_model
from vimesanet.weights import load_imagenet_backbone, state_sha256

pytestmark = pytest.mark.equivalence
SIZES = ("t", "s", "b")


def frozen(model):
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def features(backbone, x) -> list[torch.Tensor]:
    pyramid = backbone.forward_pyramid(x)
    return [pyramid.stride2, *pyramid.stages]


@pytest.fixture(scope="module")
def outputs(imagenet_dir) -> dict:
    x = inputs.imagenet_input()
    out = {}
    for size in SIZES:
        backbone = build_model(f"vimesanet_{size}")
        out[f"{size}_record"] = load_imagenet_backbone(backbone, imagenet_dir / G.IMAGENET[size])
        out[size] = features(frozen(backbone), x)
    grey = build_model("vimesanet_s", in_channels=1, stride1_channels=24, drop_path_rate=0.1)
    load_imagenet_backbone(grey, imagenet_dir / G.IMAGENET["s"])
    out["s_grey_state_sha256"] = state_sha256({k: v for k, v in grey.state_dict().items()
                                               if not k.startswith("stem.stride1.")})
    out["s_grey"] = features(frozen(grey), x[:, :1])
    torch.manual_seed(G.SEED)
    model = build_model("vimesanet_s_ic")
    out["pre_load"] = state_sha256(model.state_dict())
    load_imagenet_backbone(model.backbone, imagenet_dir / G.IMAGENET["s"])
    out["post_load"] = state_sha256(model.state_dict())
    out["rng"] = hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
    return out


def test_backbones_load_strictly(outputs):
    for size in SIZES:
        record = outputs[f"{size}_record"]
        assert record["missing_keys"] == [] and not record["folded"]
        assert 0.0 < json.loads(record["metadata"]["top1"])["val"] < 1.0


def test_against_golden(outputs, golden):
    expected = golden["imagenet"]
    for size, digest in expected["exports"].items():
        if outputs[f"{size}_record"]["metadata"].get("source_sha256") != digest:
            pytest.skip("the goldens were written for other weights")
    exact = G.same_environment(golden)
    for name in (*SIZES, "s_grey"):
        for tensor, summary in zip(outputs[name], expected[name], strict=True):
            G.check(tensor, summary, exact)
    assert outputs["s_grey_state_sha256"] == expected["s_grey_state_sha256"]
    seeded = golden["seeded"]
    assert (outputs["pre_load"], outputs["post_load"], outputs["rng"]) == (
        seeded["pre_load"], seeded["post_load"], seeded["rng"])
