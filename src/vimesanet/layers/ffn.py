# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Feed-forward networks of the ViMesaBlock: SwiGLU, and ConvSwiGLU with a depthwise 3x3 convolution in the gated
hidden layer (a convolutional feed-forward network)."""
from __future__ import annotations

from torch import Tensor, nn
from torch.nn import functional as F


class SwiGLU(nn.Module):
    """``out_proj(value * silu(gate))`` on channels-last inputs; hidden width ``8 * dim // 3`` by default."""

    def __init__(self, dim: int, hidden_dim: int | None = None) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim if hidden_dim is not None else 8 * dim // 3
        self.in_proj = nn.Linear(dim, 2 * self.hidden_dim, bias=False)
        self.out_proj = nn.Linear(self.hidden_dim, dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        value, gate = self.in_proj(x).chunk(2, dim=-1)
        return self.out_proj(value * F.silu(gate))


class _ZeroInitConv2d(nn.Conv2d):
    """A Conv2d initialised to zero without drawing random numbers."""

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)


class ConvSwiGLU(SwiGLU):
    """SwiGLU with a residual depthwise 3x3 convolution of the gated hidden map before the output projection.

    The convolution starts at zero, so a new ConvSwiGLU computes SwiGLU's function; its construction draws no random
    numbers, so a seeded model draws the same initial weights with either feed-forward network. Inputs are
    channels-last ``[B, H, W, dim]``.
    """

    def __init__(self, dim: int, hidden_dim: int | None = None) -> None:
        super().__init__(dim, hidden_dim)
        size = self.hidden_dim
        self.local = _ZeroInitConv2d(size, size, kernel_size=3, padding=1, groups=size, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        value, gate = self.in_proj(x).chunk(2, dim=-1)
        y = value * F.silu(gate)
        y = y + self.local(y.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        return self.out_proj(y)
