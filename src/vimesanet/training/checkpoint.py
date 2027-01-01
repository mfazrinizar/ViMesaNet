# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Training checkpoints: everything a run needs to continue exactly where it stopped.

A checkpoint is one safetensors file holding the tensors

    model.<name>                      the weights
    ema.<name>                        the moving average
    optimizer.<group>.<index>.<key>   AdamW's state (``step``, ``exp_avg``, ``exp_avg_sq``) per group and parameter
    rng.cpu, rng.cuda                 the generators training draws from (stochastic depth)

and, as metadata, the model's ``config`` and the run's ``state`` (JSON: the steps done, the EMA's update count, the
run's key and log). It is written to a temporary name and renamed, so a stopped run always finds a whole checkpoint.
Learning rates are not stored: they follow from the step (:func:`vimesanet.training.optim.set_learning_rates`).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import torch
from torch import nn

from .ema import EMA

FORMAT = "vimesanet-training"
FORMAT_VERSION = "1"
OPTIMIZER_KEYS = ("step", "exp_avg", "exp_avg_sq")


def rng_state(device: torch.device) -> dict[str, torch.Tensor]:
    state = dict(cpu=torch.get_rng_state())
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    return state


def set_rng_state(state: dict[str, torch.Tensor], device: torch.device) -> None:
    torch.set_rng_state(state["cpu"])
    if device.type == "cuda":
        if "cuda" not in state:
            raise ValueError("the checkpoint holds no CUDA generator state")
        torch.cuda.set_rng_state(state["cuda"], device)


def save_checkpoint(path: str | os.PathLike, model: nn.Module, optimizer: torch.optim.Optimizer, ema: EMA,
                    state: dict, device: torch.device) -> None:
    """Write a checkpoint (module docstring)."""
    from safetensors.torch import save_file

    tensors = {f"model.{name}": t.detach().cpu().contiguous() for name, t in model.state_dict().items()}
    tensors.update({f"ema.{name}": t.detach().cpu().contiguous() for name, t in ema.state_dict().items()})
    for g, group in enumerate(optimizer.param_groups):
        for i, p in enumerate(group["params"]):
            for key, value in optimizer.state.get(p, {}).items():
                if key not in OPTIMIZER_KEYS:
                    raise ValueError(f"an optimiser state entry {key!r} beyond AdamW's")
                tensors[f"optimizer.{g}.{i}.{key}"] = value.detach().cpu().contiguous()
    tensors.update({f"rng.{name}": t.cpu().contiguous() for name, t in rng_state(device).items()})
    metadata = dict(format=FORMAT, format_version=FORMAT_VERSION,
                    config=json.dumps(getattr(model, "config", {}), sort_keys=True),
                    state=json.dumps(dict(state, ema_updates=ema.updates), sort_keys=True))
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    save_file(tensors, str(part), metadata=metadata)
    os.replace(part, target)


def load_checkpoint(path: str | os.PathLike, model: nn.Module, optimizer: torch.optim.Optimizer, ema: EMA,
                    device: torch.device) -> dict:
    """Restore a checkpoint into the model, the optimiser, the average and the generators; returns the run's state."""
    from safetensors import safe_open
    from safetensors.torch import load_file

    with safe_open(str(path), framework="pt") as handle:
        metadata = dict(handle.metadata() or {})
    if metadata.get("format") != FORMAT:
        raise ValueError(f"{path} is not a training checkpoint")
    if json.loads(metadata["config"]) != json.loads(json.dumps(getattr(model, "config", {}))):
        raise ValueError(f"{path} holds a model of another configuration")
    state = json.loads(metadata["state"])
    tensors = load_file(str(path))
    weights = {name[len("model."):]: t for name, t in tensors.items() if name.startswith("model.")}
    model.load_state_dict(weights, strict=True)
    ema.load_state({name[len("ema."):]: t.to(device) for name, t in tensors.items() if name.startswith("ema.")},
                   state["ema_updates"])
    optimizer.state.clear()
    for g, group in enumerate(optimizer.param_groups):
        for i, p in enumerate(group["params"]):
            held = {key: tensors[f"optimizer.{g}.{i}.{key}"] for key in OPTIMIZER_KEYS
                    if f"optimizer.{g}.{i}.{key}" in tensors}
            if held:
                held["exp_avg"] = held["exp_avg"].to(p.device)
                held["exp_avg_sq"] = held["exp_avg_sq"].to(p.device)
                optimizer.state[p] = held
    set_rng_state({name[len("rng."):]: t for name, t in tensors.items() if name.startswith("rng.")}, device)
    return state
