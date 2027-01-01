# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Named model configurations.

- ``vimesanet_t``, ``vimesanet_s``, ``vimesanet_b``: the ViMesaNet backbones as pretrained on ImageNet-1k (RGB input,
  output stride 32, ConvSwiGLU feed-forward networks, value width 64 in stages 3 and 4).
- ``vimesanet_s_ic``: ViMesaNet-IC on a one-channel ViMesaNet-S trunk with a 24-channel stride-1 stem branch, output
  stride 16, stochastic depth 0.1, read key widths set for 256-pixel training slices.

``build_model(name, **overrides)`` builds a configuration in a fixed order (trunk, decoder, reads), so a build after
``torch.manual_seed(s)`` is reproducible; overrides replace top-level arguments (for ``*_ic`` models,
``backbone=dict(...)`` updates the trunk's arguments).
"""
from __future__ import annotations

import copy

from torch import nn

from .backbone import CONFIGS, ViMesaNet
from .ic import ViMesaNetIC

BACKBONES: dict[str, dict] = {f"vimesanet_{size}": dict(config) for size, config in CONFIGS.items()}
IC_MODELS: dict[str, dict] = {
    "vimesanet_s_ic": dict(
        backbone=dict(CONFIGS["s"], in_channels=1, stride1_channels=24, drop_path_rate=0.1, output_stride=16),
        train_size=256,
    ),
}


def list_models() -> list[str]:
    return sorted([*BACKBONES, *IC_MODELS])


def model_config(name: str) -> dict:
    """The keyword arguments a name stands for (a copy)."""
    if name in BACKBONES:
        return copy.deepcopy(BACKBONES[name])
    if name in IC_MODELS:
        return copy.deepcopy(IC_MODELS[name])
    raise ValueError(f"unknown model {name!r}; choose from {list_models()}")


def build_model(name: str, **overrides) -> nn.Module:
    """Build a named configuration (module docstring)."""
    config = model_config(name)
    if name in BACKBONES:
        return ViMesaNet(**dict(config, **overrides))
    backbone = dict(config.pop("backbone"), **overrides.pop("backbone", {}))
    return ViMesaNetIC(ViMesaNet(**backbone), **dict(config, **overrides))


def build_from_config(config: dict) -> nn.Module:
    """Rebuild a model from its ``config`` attribute (as stored with saved weights)."""
    config = copy.deepcopy(dict(config))
    if "backbone" in config:
        return ViMesaNetIC(ViMesaNet(**config.pop("backbone")), **config)
    return ViMesaNet(**config)
