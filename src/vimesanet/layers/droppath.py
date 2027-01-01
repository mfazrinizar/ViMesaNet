# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Stochastic depth on a residual branch."""
from __future__ import annotations

from torch import Tensor, nn


class DropPath(nn.Module):
    """Per-sample stochastic depth (training only); kept branches are scaled by ``1 / (1 - drop_prob)``.

    ``phases > 1`` serves a stage run on polyphase sub-grids stacked along the batch (phase-major: row
    ``k * B + b`` is phase ``k`` of sample ``b``): one mask is drawn per sample and shared by its phases, the same
    draw as the stage's at full resolution.
    """

    def __init__(self, drop_prob: float = 0.0, *, phases: int = 1) -> None:
        super().__init__()
        if not 0.0 <= drop_prob < 1.0:
            raise ValueError("drop_prob must lie in [0, 1)")
        if phases < 1:
            raise ValueError("phases must be positive")
        self.drop_prob = float(drop_prob)
        self.phases = int(phases)

    def forward(self, x: Tensor) -> Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        if self.phases == 1:
            mask = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep)
            return x * mask / keep
        if x.shape[0] % self.phases:
            raise ValueError(f"a batch of {x.shape[0]} rows does not hold {self.phases} phases per sample")
        mask = x.new_empty((x.shape[0] // self.phases,) + (1,) * (x.ndim - 1)).bernoulli_(keep)
        return x * mask.repeat(self.phases, *([1] * (x.ndim - 1))) / keep

    def extra_repr(self) -> str:
        return f"drop_prob={self.drop_prob}" + (f", phases={self.phases}" if self.phases > 1 else "")
