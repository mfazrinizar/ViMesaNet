# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""The optimiser and the learning-rate schedule of ViMesaNet-IC training.

AdamW (betas 0.9 / 0.999, eps 1e-8, weight decay 0.05 on every parameter) in two groups: the parts that ImageNet
pretraining does not hold (the support reads, the decoder and the stride-1 stem branch: :data:`NEW_PREFIXES`) at the
learning rate, and the pretrained trunk at ``shell_lr_multiplier`` times it. Without a pretrained trunk (multiplier 1)
there is one group. Within a group the parameters keep the model's order.

Schedule: the learning rate of step ``s`` (0-based) is ``base * min(1, (s + 1) / W) * (1 + cos(pi min(1, s / N))) / 2``,
a linear warm-up over ``W`` steps (default ``max(1, N // 20)``) times a cosine from 1 to 0 over the ``N`` steps.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import nn

NEW_PREFIXES = ("reads.", "decoder.", "backbone.stem.stride1.")


def default_warmup(steps: int) -> int:
    return max(1, int(steps) // 20)


def lr_factor(step: int, steps: int, warmup: int) -> float:
    """The schedule's factor at 0-based ``step`` (module docstring)."""
    return min(1.0, (step + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / steps)))


def is_new(name: str) -> bool:
    """Whether a parameter is one of the parts ImageNet pretraining does not hold."""
    return name.startswith(NEW_PREFIXES)


def parameter_groups(model: nn.Module, lr: float, shell_lr_multiplier: float = 1.0) -> list[dict]:
    """``[new parts at lr, trunk at shell_lr_multiplier x lr]`` (one group at multiplier 1)."""
    named = list(model.named_parameters())
    if shell_lr_multiplier == 1.0:
        return [dict(params=[p for _, p in named], lr=lr, name="all")]
    return [dict(params=[p for n, p in named if is_new(n)], lr=lr, name="new"),
            dict(params=[p for n, p in named if not is_new(n)], lr=shell_lr_multiplier * lr, name="trunk")]


def build_optimizer(model: nn.Module, *, lr: float, shell_lr_multiplier: float = 1.0, weight_decay: float = 0.05,
                    betas: Sequence[float] = (0.9, 0.999), eps: float = 1e-8) -> torch.optim.AdamW:
    """AdamW over :func:`parameter_groups`; each group keeps its base rate as ``initial_lr``."""
    groups = parameter_groups(model, lr, shell_lr_multiplier)
    optimizer = torch.optim.AdamW(groups, lr, weight_decay=weight_decay, betas=tuple(betas), eps=eps)
    for group in optimizer.param_groups:
        group["initial_lr"] = group["lr"]
    return optimizer


def set_learning_rates(optimizer: torch.optim.Optimizer, step: int, steps: int, warmup: int) -> float:
    """Every group's rate for 0-based ``step``; returns the first group's."""
    factor = lr_factor(step, steps, warmup)
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * factor
    return optimizer.param_groups[0]["lr"]
