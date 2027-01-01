# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""The exponential moving average of the weights, whose final state is the released model.

The average starts from the model's weights as training starts and is updated after every optimiser step ``t``
(0-based) as ``ema = d ema + (1 - d) theta`` with the warm-up ``d = min(decay, (1 + t) / (10 + t))``: the average
follows the weights closely early on and reaches the cap ``decay`` (0.999) only at step 8,991, so a run of 4,500 or
3,000 steps ends at ``d = 0.998`` or ``0.997``. Every floating entry of the state dict is averaged in FP32; other
entries are copied.
"""
from __future__ import annotations

import math
from collections.abc import Mapping

import torch
from torch import Tensor, nn

DECAY = 0.999


def ema_decay(update: int, decay: float = DECAY) -> float:
    """The decay of the 0-based update ``update`` (module docstring)."""
    return min(decay, (1.0 + update) / (10.0 + update))


class EMA:
    """The moving average of a model's state (module docstring)."""

    def __init__(self, model: nn.Module, decay: float = DECAY) -> None:
        decay = float(decay)
        if not (math.isfinite(decay) and 0.0 < decay < 1.0):
            raise ValueError(f"the EMA decay must be in (0, 1), not {decay}")
        self.decay = decay
        self.updates = 0
        self.state: dict[str, Tensor] = {}
        for name, tensor in model.state_dict().items():
            held = tensor.detach().clone()
            self.state[name] = held.float() if held.is_floating_point() else held

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """One update after an optimiser step."""
        live = model.state_dict(keep_vars=True)
        if list(live) != list(self.state):
            raise RuntimeError("the model's state entries are not the average's")
        averaged, raw = [], []
        for name, held in self.state.items():
            tensor = live[name].detach()
            if held.is_floating_point():
                averaged.append(held)
                raw.append(tensor if tensor.dtype == torch.float32 else tensor.float())
            else:
                held.copy_(tensor)
        d = ema_decay(self.updates, self.decay)
        if averaged:
            torch._foreach_mul_(averaged, d)
            torch._foreach_add_(averaged, raw, alpha=1.0 - d)
        self.updates += 1

    def state_dict(self) -> dict[str, Tensor]:
        """The averaged state (the tensors themselves)."""
        return self.state

    def load_state(self, state: Mapping[str, Tensor], updates: int) -> None:
        """Restore a saved average (same entries, shapes and dtypes) and its update count."""
        if set(state) != set(self.state):
            raise ValueError("the saved average's entries are not the model's")
        for name, held in self.state.items():
            tensor = state[name]
            if tensor.shape != held.shape or tensor.dtype != held.dtype:
                raise ValueError(f"the saved average's {name} is {tensor.dtype} {tuple(tensor.shape)}")
            held.copy_(tensor)
        self.updates = int(updates)

    def copy_to(self, model: nn.Module) -> nn.Module:
        """Load the averaged weights into ``model`` (strictly) and return it."""
        model.load_state_dict({name: tensor.to(model.state_dict()[name].dtype) for name, tensor in self.state.items()},
                              strict=True)
        return model
