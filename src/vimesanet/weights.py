# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Loading and saving weights.

Released weights are safetensors files (:func:`save_weights`): the model's state dict and, as metadata, the model
class, its ``config`` (JSON), the state's SHA-256 (:func:`state_sha256`) and descriptive fields (for instance
``weights``: ``ema`` or ``raw``).

- :func:`load_model` builds the model a file describes and loads it (evaluation mode).
- :func:`load_weights` loads a file into a model of the same configuration.
- :func:`load_imagenet_backbone` loads a ViMesaNet backbone pretrained on ImageNet-1k (an RGB ViMesaNet file) into a
  backbone, either the same RGB architecture or a one-channel trunk as the few-shot initialisation: the first stem
  convolution is summed over its three input channels in FP64 (equal to repeating a grey image to RGB), and the
  trunk's stride-1 stem branch, which ImageNet training does not have, keeps its initial weights.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Mapping
from pathlib import Path

from torch import Tensor, nn

from .models.backbone import ViMesaNet
from .models.registry import build_from_config

FORMAT = "vimesanet"
FORMAT_VERSION = "1"
TRUNK_FIELDS = ("in_channels", "stride1_channels", "drop_path_rate", "output_stride")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_RESERVED = ("format", "format_version", "model", "config", "state_sha256")


def file_sha256(path: str | os.PathLike) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def state_sha256(state: Mapping[str, Tensor]) -> str:
    """SHA-256 over a state dict's names, dtypes, shapes and bytes, in sorted name order (independent of pickling)."""
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _read_checked(path: str | os.PathLike, sha256: str | None) -> bytes:
    data = Path(path).read_bytes()
    if sha256 is not None:
        pinned = str(sha256).lower()
        if not _SHA256.fullmatch(pinned):
            raise ValueError("sha256 must be 64 hexadecimal digits")
        actual = hashlib.sha256(data).hexdigest()
        if actual != pinned:
            raise ValueError(f"{path}: SHA-256 {actual} differs from the expected {pinned}")
    return data


def save_weights(model: nn.Module, path: str | os.PathLike, *, metadata: Mapping[str, str] | None = None) -> str:
    """Write ``model``'s state dict and config to a safetensors file; returns the file's SHA-256."""
    config = getattr(model, "config", None)
    if config is None:
        raise TypeError("save_weights takes a ViMesaNet or ViMesaNetIC model (a module with a config)")
    return save_state(model.state_dict(), config, path, model=type(model).__name__, metadata=metadata)


def save_state(state: Mapping[str, Tensor], config: Mapping, path: str | os.PathLike, *, model: str,
               metadata: Mapping[str, str] | None = None) -> str:
    """Write a state dict of the model class ``model`` with its ``config`` (:func:`save_weights`'s format, for weights
    held outside a module, such as a moving average); returns the file's SHA-256."""
    from safetensors.torch import save_file

    state = {name: tensor.detach().cpu().contiguous() for name, tensor in state.items()}
    info = {"format": FORMAT, "format_version": FORMAT_VERSION, "model": str(model),
            "config": json.dumps(dict(config), sort_keys=True), "state_sha256": state_sha256(state)}
    for key, value in (metadata or {}).items():
        if key in _RESERVED:
            raise ValueError(f"metadata key {key!r} is reserved")
        info[str(key)] = str(value)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    save_file(state, str(target), metadata=info)
    return file_sha256(target)


def read_metadata(path: str | os.PathLike) -> dict[str, str]:
    from safetensors import safe_open

    with safe_open(str(path), framework="pt") as handle:
        return dict(handle.metadata() or {})


def _read_state(path: str | os.PathLike, sha256: str | None) -> tuple[dict[str, Tensor], dict[str, str]]:
    from safetensors.torch import load

    data = _read_checked(path, sha256)
    metadata = read_metadata(path)
    if metadata.get("format") != FORMAT or "config" not in metadata:
        raise ValueError(f"{path} is not a {FORMAT} weights file")
    state = load(data)
    if "state_sha256" in metadata and state_sha256(state) != metadata["state_sha256"]:
        raise ValueError(f"{path}: the tensors do not match the recorded state SHA-256")
    return state, metadata


def load_weights(model: nn.Module, path: str | os.PathLike, *, sha256: str | None = None) -> dict[str, str]:
    """Load a :func:`save_weights` file into ``model`` strictly (same config, same keys and shapes); returns the
    file's metadata."""
    state, metadata = _read_state(path, sha256)
    config = getattr(model, "config", None)
    if config is not None and json.loads(metadata["config"]) != json.loads(json.dumps(config)):
        raise ValueError(f"{path} holds weights of another configuration")
    model.load_state_dict(state, strict=True)
    return metadata


def load_model(path: str | os.PathLike, *, sha256: str | None = None) -> nn.Module:
    """Build the model a :func:`save_weights` file describes and load its weights (evaluation mode)."""
    metadata = read_metadata(path)
    if metadata.get("format") != FORMAT or "config" not in metadata:
        raise ValueError(f"{path} is not a {FORMAT} weights file")
    model = build_from_config(json.loads(metadata["config"]))
    load_weights(model, path, sha256=sha256)
    return model.eval()


def load_imagenet_backbone(backbone: ViMesaNet, path: str | os.PathLike, *, sha256: str | None = None) -> dict:
    """Load released ImageNet-1k weights of an RGB ViMesaNet into ``backbone`` (module docstring).

    The file's configuration must equal the backbone's except in :data:`TRUNK_FIELDS` (input channels, the stride-1
    stem branch, stochastic depth and output stride, which do not change any pretrained tensor's shape); the
    backbone's only tensors absent from the file may be its stride-1 stem branch. Returns ``sha256``, ``folded``,
    ``missing_keys`` and the file's ``metadata``.
    """
    if not isinstance(backbone, ViMesaNet):
        raise TypeError("load_imagenet_backbone loads into a ViMesaNet backbone (for ViMesaNet-IC: model.backbone)")
    data = _read_checked(path, sha256)
    state, metadata = _read_state(path, None)
    if metadata.get("model") != "ViMesaNet":
        raise ValueError(f"{path} does not hold ViMesaNet backbone weights")
    stored, config = json.loads(metadata["config"]), json.loads(json.dumps(backbone.config))
    if stored.get("in_channels") != 3:
        raise ValueError("ImageNet backbone weights take RGB input")
    differs = sorted(k for k in set(stored) | set(config) if k not in TRUNK_FIELDS and stored.get(k) != config.get(k))
    if differs:
        raise ValueError(f"the file's architecture differs from the backbone's in {differs}")
    if config["in_channels"] not in (1, 3):
        raise ValueError("ImageNet weights initialise RGB or one-channel backbones only")
    current = backbone.state_dict()
    expected_missing = sorted(k for k in current if k.startswith("stem.stride1.")) if config["stride1_channels"] else []
    missing, unexpected = sorted(set(current) - set(state)), sorted(set(state) - set(current))
    if missing != expected_missing or unexpected:
        raise ValueError(f"key sets differ: missing {missing} (expected {expected_missing}), unexpected {unexpected}")
    folded = config["in_channels"] == 1
    if folded:
        weight = state["stem.conv1.weight"]
        state["stem.conv1.weight"] = weight.double().sum(dim=1, keepdim=True).to(weight.dtype)
    shapes = sorted(k for k, tensor in state.items() if tensor.shape != current[k].shape)
    if shapes:
        raise ValueError(f"tensor shapes differ from the backbone's at {shapes}")
    result = backbone.load_state_dict(state, strict=False)
    if sorted(result.missing_keys) != expected_missing or result.unexpected_keys:
        raise RuntimeError(f"loading reported missing {result.missing_keys}, unexpected {result.unexpected_keys}")
    return dict(sha256=hashlib.sha256(data).hexdigest(), folded=folded, missing_keys=missing, metadata=metadata)
