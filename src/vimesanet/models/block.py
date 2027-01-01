# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""ViMesaBlock: the residual block whose spatial mixer is :class:`~vimesanet.models.vimesa.ViMesa`."""
from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..layers.droppath import DropPath
from ..layers.ffn import ConvSwiGLU, SwiGLU
from ..layers.norms import RMSNorm
from ..ops.scan import ROW_PAIR
from .vimesa import ViMesa


class ViMesaBlock(nn.Module):
    """Pre-norm residual block on channels-first maps ``[B, dim, H, W]``.

    Mixer branch: ``u = dwconv3x3(RMSNorm(x))``; L2-normalised queries and keys, values, write gate
    ``beta = sigmoid(W_beta u)`` and per-token forget gate ``gamma = sigmoid(W_gamma u)`` from ``u``; the ViMesa read;
    an output projection; a LayerScale gain. Feed-forward branch: RMSNorm, SwiGLU (or ConvSwiGLU), a LayerScale gain.
    Both branches carry stochastic depth.

    Args:
        dim: channels.
        heads, head_dim: Mesa heads and their key width ``d_k``.
        value_dim: value width ``d_v`` per head (default ``head_dim``); the solve stays in ``d_k``.
        directions: the scan pair, rows or columns.
        cg_steps: conjugate-gradient iterations of the Mesa solve.
        gamma_init: initial forget gate (the gate projection's bias).
        lambda_min, lambda_init: the ridge prior's floor and initial value.
        layer_scale: initial LayerScale gain of both branches.
        conv_ffn: use ConvSwiGLU instead of SwiGLU.
        drop_path: stochastic-depth rate.
    """

    def __init__(self, dim: int, *, heads: int, head_dim: int = 16, value_dim: int | None = None,
                 directions: Sequence[str] = ROW_PAIR, cg_steps: int = 3, gamma_init: float = 0.5,
                 lambda_min: float = 0.25, lambda_init: float = 1.0, layer_scale: float = 0.1,
                 conv_ffn: bool = False, drop_path: float = 0.0) -> None:
        super().__init__()
        if not 0.0 < gamma_init < 1.0:
            raise ValueError("gamma_init must lie strictly between 0 and 1")
        self.dim, self.heads, self.head_dim = int(dim), int(heads), int(head_dim)
        self.value_dim = int(value_dim) if value_dim is not None else self.head_dim
        query_dim, mixer_dim = self.heads * self.head_dim, self.heads * self.value_dim

        self.norm1 = RMSNorm(dim)
        self.local_encoder = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=False)
        self.q_proj = nn.Linear(dim, query_dim, bias=False)
        self.k_proj = nn.Linear(dim, query_dim, bias=False)
        self.v_proj = nn.Linear(dim, mixer_dim, bias=False)
        self.beta_proj = nn.Linear(dim, self.heads, bias=True)
        self.gamma_proj = nn.Linear(dim, self.heads, bias=True)
        nn.init.zeros_(self.beta_proj.bias)
        nn.init.constant_(self.gamma_proj.bias, math.log(gamma_init / (1.0 - gamma_init)))
        self.mixer = ViMesa(self.heads, self.head_dim, value_dim=self.value_dim, directions=directions,
                            cg_steps=cg_steps, lambda_min=lambda_min, lambda_init=lambda_init)
        self.out_proj = nn.Linear(mixer_dim, dim, bias=False)
        self.norm2 = RMSNorm(dim)
        self.ffn = ConvSwiGLU(dim) if conv_ffn else SwiGLU(dim)
        self.drop_path = DropPath(drop_path)
        self.gamma_mixer = nn.Parameter(torch.full((dim,), float(layer_scale)))
        self.gamma_ffn = nn.Parameter(torch.full((dim,), float(layer_scale)))

    @property
    def directions(self) -> tuple[str, ...]:
        return self.mixer.directions

    def _split_heads(self, x: Tensor, width: int) -> Tensor:
        return x.reshape(*x.shape[:-1], self.heads, width)

    def forward(self, x: Tensor) -> Tensor:
        normalized = self.norm1(x.permute(0, 2, 3, 1))
        local = self.local_encoder(normalized.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        query = F.normalize(self._split_heads(self.q_proj(local), self.head_dim), dim=-1, eps=1e-6)
        key = F.normalize(self._split_heads(self.k_proj(local), self.head_dim), dim=-1, eps=1e-6)
        value = self._split_heads(self.v_proj(local), self.value_dim)
        beta = torch.sigmoid(self.beta_proj(local))
        gamma = torch.sigmoid(self.gamma_proj(local))
        mixed = self.mixer(query, key, value, beta.unsqueeze(-1), gamma.unsqueeze(-1))
        mixed = self.out_proj(mixed.flatten(-2)) * self.gamma_mixer
        x = x + self.drop_path(mixed.permute(0, 3, 1, 2))
        feed_forward = self.ffn(self.norm2(x.permute(0, 2, 3, 1))) * self.gamma_ffn
        return x + self.drop_path(feed_forward.permute(0, 3, 1, 2))
