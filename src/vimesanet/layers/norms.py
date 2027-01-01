# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""RMS normalisations over the last axis; half-precision inputs reduce in FP32."""
from __future__ import annotations

import torch
from torch import Tensor, nn


def _rms_normalise(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    working = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
    variance = working.pow(2).mean(dim=-1, keepdim=True)
    inverse_rms = torch.rsqrt(variance + eps).to(dtype=x.dtype)
    return x * inverse_rms * weight.to(dtype=x.dtype)


class RMSNorm(nn.Module):
    """RMS normalisation with a learned gain ``[dim]``."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        return _rms_normalise(x, self.weight, self.eps)


class HeadRMSNorm(nn.Module):
    """RMS normalisation of ``[..., heads, dim]`` with a learned gain per head and channel."""

    def __init__(self, heads: int, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(heads, dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        return _rms_normalise(x, self.weight, self.eps)
