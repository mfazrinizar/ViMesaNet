# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
from __future__ import annotations

import pytest
import torch

from vimesanet.models import ViMesaNet, build_model
from vimesanet.weights import (
    file_sha256,
    load_imagenet_backbone,
    load_model,
    load_weights,
    read_metadata,
    save_weights,
    state_sha256,
)

TINY = dict(channels=(8, 16, 24, 32), depths=(1, 2, 3, 2), heads=2, head_dim=4, value_dims=(4, 8, 8))


def tiny_ic(seed: int = 0, **overrides):
    torch.manual_seed(seed)
    backbone = dict(TINY, in_channels=1, stride1_channels=8, drop_path_rate=0.1, output_stride=16)
    return build_model("vimesanet_s_ic", backbone=backbone, train_size=64, decoder_dim=16, head_widths=(8, 8),
                       read_value_dim=8, label_dim=4, **overrides)


def test_state_sha256_depends_on_names_shapes_and_values():
    state = {"b": torch.zeros(2), "a": torch.ones(3)}
    digest = state_sha256(state)
    assert digest == state_sha256(dict(reversed(list(state.items()))))
    assert digest != state_sha256({"b": torch.zeros(2), "a": torch.ones(1, 3)})
    assert digest != state_sha256({"b": torch.zeros(2), "a": 2 * torch.ones(3)})


def test_safetensors_round_trip(tmp_path):
    model = tiny_ic(seed=1)
    path = tmp_path / "model.safetensors"
    digest = save_weights(model, path, metadata={"note": "test"})
    assert digest == file_sha256(path)
    other = tiny_ic(seed=2)
    metadata = load_weights(other, path, sha256=digest)
    assert metadata["note"] == "test" and metadata["model"] == "ViMesaNetIC"
    assert state_sha256(other.state_dict()) == state_sha256(model.state_dict()) == metadata["state_sha256"]
    rebuilt = load_model(path)
    assert not rebuilt.training and state_sha256(rebuilt.state_dict()) == metadata["state_sha256"]
    with pytest.raises(ValueError):
        load_weights(tiny_ic(passes=3), path)
    with pytest.raises(ValueError):
        load_weights(other, path, sha256="0" * 64)
    with pytest.raises(ValueError):
        save_weights(model, tmp_path / "x.safetensors", metadata={"config": "{}"})


def test_imagenet_backbone_loads_into_rgb_and_one_channel_backbones(tmp_path):
    torch.manual_seed(0)
    source = ViMesaNet(**TINY)
    path = tmp_path / "in1k.safetensors"
    save_weights(source, path, metadata={"weights": "ema"})
    rgb = ViMesaNet(**TINY)
    record = load_imagenet_backbone(rgb, path, sha256=file_sha256(path))
    assert record["missing_keys"] == [] and not record["folded"] and record["metadata"]["weights"] == "ema"
    assert state_sha256(rgb.state_dict()) == state_sha256(source.state_dict())
    grey = ViMesaNet(**TINY, in_channels=1, stride1_channels=8, output_stride=16, drop_path_rate=0.1)
    record = load_imagenet_backbone(grey, path)
    assert record["folded"] and record["missing_keys"] == ["stem.stride1.0.weight", "stem.stride1.1.bias",
                                                            "stem.stride1.1.weight"]
    torch.testing.assert_close(grey.stem.conv1.weight, source.stem.conv1.weight.sum(dim=1, keepdim=True))
    x = torch.randn(1, 1, 64, 64)
    torch.testing.assert_close(source.stem.conv1(x.repeat(1, 3, 1, 1)), grey.stem.conv1(x), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("change", ["heads", "not_backbone", "hash", "grey_source"])
def test_imagenet_backbone_refusals(tmp_path, change):
    torch.manual_seed(0)
    path = tmp_path / "w.safetensors"
    if change == "not_backbone":
        save_weights(tiny_ic(), path)
    elif change == "grey_source":
        save_weights(ViMesaNet(**TINY, in_channels=1), path)
    else:
        save_weights(ViMesaNet(**TINY), path)
    target = ViMesaNet(**dict(TINY, heads=4)) if change == "heads" else ViMesaNet(**TINY)
    with pytest.raises(ValueError):
        load_imagenet_backbone(target, path, sha256="0" * 64 if change == "hash" else None)
    assert read_metadata(path)["format"] == "vimesanet"
