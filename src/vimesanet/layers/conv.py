# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Convolutional building blocks of the high-resolution stages and the decoder."""
from __future__ import annotations

from torch import Tensor, nn

from .droppath import DropPath


def group_count(channels: int) -> int:
    """GroupNorm groups: the largest of 8, 4, 2 that leaves at least two channels per group, else 1."""
    for groups in (8, 4, 2, 1):
        if channels % groups == 0 and channels // groups >= 2:
            return groups
    return 1


class ConvLocalBlock(nn.Module):
    """Residual block ``GELU(x + norm2(conv2(GELU(norm1(conv1(x))))))`` with dense 3x3 convolutions and GroupNorm."""

    def __init__(self, dim: int, *, drop_path: float = 0.0) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(dim, dim, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(group_count(dim), dim)
        self.conv2 = nn.Conv2d(dim, dim, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(group_count(dim), dim)
        self.act = nn.GELU()
        self.drop_path = DropPath(drop_path)

    def forward(self, x: Tensor) -> Tensor:
        y = self.conv2(self.act(self.norm1(self.conv1(x))))
        return self.act(x + self.drop_path(self.norm2(y)))
