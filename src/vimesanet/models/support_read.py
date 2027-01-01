# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""The support read of ViMesaNet-IC: an exact ridge regression of the support's values on its keys, read at the
query tokens of one stage.

Per stage and read head, over the support tokens ``x`` (``u = RMSNorm(x)``):

- keys ``k = W_k u``; values ``v = W_v [u ; E(y)]``, where ``y`` is the token's support-mask area fraction (the mask
  pooled to the stage grid) and ``E`` a linear label embedding, so the keys stay label-free; write gate
  ``beta = sigmoid(W_beta u)``;
- the state, summed in FP64 over all support tokens with token weights ``omega`` (no forgetting):
  ``K = sum omega beta k k^T`` and ``G = sum omega beta v k^T``; it is fixed-size, ``d_v x d_k`` and ``d_k x d_k``
  per head, whatever the number of support slices;
- the ridge weights ``W = G (K + Lambda)^{-1}`` with ``Lambda = softplus(raw_lambda) + lambda_min`` per head and key
  dimension, by an FP64 Cholesky solve (:func:`vimesanet.ops.ridge.ridge_solve`), cast to the keys' dtype.

A query token ``x_q`` is read with the same key projection (``q = W_k RMSNorm(x_q)``), so the prediction ``W q``
is taken in the space the regression was fitted in. The read is normalised per head, projected back to the stage
width and scaled by a per-channel LayerScale gain before it is added to the query's feature map.

Leave-one-out weighting (:meth:`RidgeSupportRead.leave_one_out_state`). From one solve of the stacked rows
``[G ; K_tok]`` every support token gets its leverage ``h_i = beta_i k_i^T A^{-1} k_i`` and its exact leave-one-out
residual ``r_i = ||v_i - W k_i|| / (1 - h_i)``; the weights ``w_i = 1 + alpha min(r_i / mean r, clip)``, divided by
their mean, re-weight the support in a second solve, so tokens the rest of the support predicts badly count more.
The weights carry no gradient.

Transductive update (:meth:`RidgeSupportRead.add_tokens`). Weighted query tokens with pseudo-labels enter the sums
of a support state, per query sample, and the weights are solved again: a low-rank update whose read costs the same.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..layers.norms import RMSNorm
from ..ops.ridge import ridge_solve


def key_dims(channels, *, train_size: int, reductions=(4, 8, 16, 32), cap: int = 64,
             tokens_per_key: int = 4) -> tuple[int, ...]:
    """Key width per stage: ``min(cap, C_s, N_s // tokens_per_key)``, ``N_s`` the tokens of one ``train_size``
    square slice at the stage's stride (at least ``tokens_per_key`` tokens per key dimension for one slice)."""
    dims = []
    for width, reduction in zip(channels, reductions, strict=True):
        if train_size % reduction:
            raise ValueError(f"train_size {train_size} is not divisible by the stage stride {reduction}")
        dim = int(min(cap, width, (train_size // reduction) ** 2 // tokens_per_key))
        if dim < 1:
            raise ValueError(f"train_size {train_size} is too small for stride {reduction}")
        dims.append(dim)
    return tuple(dims)


def _at_least_fp32(x: Tensor) -> Tensor:
    return x.to(torch.promote_types(x.dtype, torch.float32))


class RidgeSupportRead(nn.Module):
    """The support read of one stage (module docstring).

    Args:
        dim: stage width ``C``.
        heads, key_dim, value_dim: read heads, key width ``d_k`` and value width ``d_v``.
        label_dim: width of the label embedding folded into the values.
        layer_scale: initial gain of the read branch.
        lambda_min, lambda_init: floor and initial value of the ridge prior.
    """

    def __init__(self, dim: int, *, heads: int = 2, key_dim: int = 64, value_dim: int = 64, label_dim: int = 16,
                 layer_scale: float = 0.1, lambda_min: float = 0.25, lambda_init: float = 1.0) -> None:
        super().__init__()
        if min(dim, heads, key_dim, value_dim, label_dim) < 1:
            raise ValueError("dim, heads, key_dim, value_dim and label_dim must be positive")
        if not 0.0 < lambda_min < lambda_init:
            raise ValueError("need 0 < lambda_min < lambda_init")
        self.dim, self.heads, self.key_dim, self.value_dim, self.label_dim = dim, heads, key_dim, value_dim, label_dim
        self.lambda_min = float(lambda_min)
        self.norm = RMSNorm(dim)
        # The released weights were initialised with a separate query projection drawn here; one matrix of its shape
        # is drawn and discarded, so a seeded build reproduces their initial weights.
        nn.init.kaiming_uniform_(torch.empty(heads * key_dim, dim), a=math.sqrt(5))
        self.k_proj = nn.Linear(dim, heads * key_dim, bias=False)
        self.label_embed = nn.Linear(1, label_dim)
        self.v_proj = nn.Linear(dim + label_dim, heads * value_dim, bias=False)
        self.beta_proj = nn.Linear(dim, heads)
        nn.init.zeros_(self.beta_proj.bias)
        self.out_proj = nn.Linear(heads * value_dim, dim, bias=False)
        self.read_norm = nn.RMSNorm(value_dim)
        self.gamma = nn.Parameter(torch.full((dim,), float(layer_scale)))
        self.raw_lambda = nn.Parameter(torch.full((heads, key_dim), math.log(math.expm1(lambda_init - lambda_min))))

    @property
    def lambda_diag(self) -> Tensor:
        return F.softplus(self.raw_lambda) + self.lambda_min

    def split_heads(self, x: Tensor, width: int) -> Tensor:
        return x.reshape(*x.shape[:-1], self.heads, width).transpose(-3, -2)       # [B, h, N, width]

    # ------------------------------------------------------------------ the regression
    def terms(self, tokens: Tensor, labels: Tensor) -> tuple[Tensor, Tensor, Tensor, torch.dtype]:
        """FP64 keys ``[B, h, N, d_k]``, values ``[B, h, N, d_v]`` and write gates ``[B, h, N, 1]`` of tokens
        ``[B, N, C]`` with labels ``[B, N]`` in [0, 1], and the dtype the weights are cast to."""
        if tokens.ndim != 3 or tokens.shape[-1] != self.dim or labels.shape != tokens.shape[:2]:
            raise ValueError(f"expected tokens [B, N, {self.dim}] and labels [B, N]")
        u = self.norm(tokens)
        labels = labels.to(u.dtype)
        k = self.split_heads(self.k_proj(u), self.key_dim)
        v = self.split_heads(self.v_proj(torch.cat([u, self.label_embed(labels.unsqueeze(-1))], -1)), self.value_dim)
        logit = self.beta_proj(u).transpose(-1, -2).unsqueeze(-1)
        with torch.autocast(device_type=u.device.type, enabled=False):
            k, v, logit = _at_least_fp32(k), _at_least_fp32(v), _at_least_fp32(logit)
            beta = torch.sigmoid(logit)
            return k.double(), v.double(), beta.double(), k.dtype

    def sums(self, tokens: Tensor, labels: Tensor, weight: Tensor | None = None) -> tuple[Tensor, Tensor, torch.dtype]:
        """FP64 sums ``K`` ``[B, h, d_k, d_k]`` and ``G`` ``[B, h, d_v, d_k]`` of tokens ``[B, N, C]`` with labels
        ``[B, N]``; ``weight`` ``[B, N]`` (detached) scales each token's write gate."""
        k, v, beta, dtype = self.terms(tokens, labels)
        with torch.autocast(device_type=k.device.type, enabled=False):
            if weight is not None:
                beta = beta * weight.detach().double()[:, None, :, None]
            kk = (k * beta).transpose(-1, -2) @ k
            g = (v * beta).transpose(-1, -2) @ k
        return kk, g, dtype

    def solve(self, kk: Tensor, g: Tensor, dtype: torch.dtype) -> Tensor:
        """``W = G (K + Lambda)^{-1}`` in FP64, cast to ``dtype``."""
        with torch.autocast(device_type=kk.device.type, enabled=False):
            a = kk + torch.diag_embed(self.lambda_diag.double())
            return ridge_solve(g, a).to(dtype)

    def leave_one_out_state(self, tokens: Tensor, labels: Tensor, *, alpha: float = 1.0, clip: float = 3.0,
                            normalise: bool = True) -> tuple[Tensor, Tensor, Tensor]:
        """``(K_w, G_w, W)`` of the support re-weighted by its leave-one-out residuals (module docstring)."""
        k, v, beta, dtype = self.terms(tokens, labels)
        with torch.autocast(device_type=k.device.type, enabled=False):
            lam = self.lambda_diag.double()
            with torch.no_grad():
                kk = (k * beta).transpose(-1, -2) @ k
                g = (v * beta).transpose(-1, -2) @ k
                rows = ridge_solve(torch.cat([g, k], dim=-2), kk + torch.diag_embed(lam))   # [W ; Z], one solve
                fit, z = rows[..., :self.value_dim, :], rows[..., self.value_dim:, :]
                leverage = beta * (k * z).sum(-1, keepdim=True)
                residual = (v - k @ fit.transpose(-1, -2)).norm(dim=-1, keepdim=True) / (1.0 - leverage).clamp_min(
                    1e-12)
                relative = residual / residual.mean(-2, keepdim=True).clamp_min(1e-30)
                extra = 1.0 + alpha * relative.clamp(max=clip)
                if normalise:
                    extra = extra / extra.mean(-2, keepdim=True)
            weighted = beta * extra
            kk_w = (k * weighted).transpose(-1, -2) @ k
            g_w = (v * weighted).transpose(-1, -2) @ k
            w = ridge_solve(g_w, kk_w + torch.diag_embed(lam)).to(dtype)
        return kk_w, g_w, w

    def add_tokens(self, kk: Tensor, g: Tensor, tokens: Tensor, labels: Tensor,
                   weight: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """``(K', G', W')`` of a state ``(K, G)`` with weighted tokens ``[B, N, C]`` (labels ``[B, N]``) added per
        sample."""
        kk_q, g_q, dtype = self.sums(tokens, labels, weight)
        kk, g = kk + kk_q, g + g_q
        return kk, g, self.solve(kk, g, dtype)

    # ------------------------------------------------------------------ the read
    def queries(self, tokens: Tensor) -> Tensor:
        """Query heads ``[B, h, M, d_k]`` of tokens ``[B, M, C]``: the key projection of the normed tokens."""
        return self.split_heads(self.k_proj(self.norm(tokens)), self.key_dim)

    def read(self, w: Tensor, tokens: Tensor) -> Tensor:
        """The raw read ``W q`` ``[B, h, M, d_v]`` of tokens ``[B, M, C]``; ``w`` of batch 1 is shared."""
        q = self.queries(tokens)
        with torch.autocast(device_type=q.device.type, enabled=False):
            raw = _at_least_fp32(q) @ w.transpose(-1, -2)
        return raw.to(tokens.dtype)

    def inject(self, raw: Tensor) -> Tensor:
        """The read branch's increment ``[B, M, C]``: per-head RMS norm, output projection, LayerScale gain."""
        out = self.read_norm(raw).transpose(-3, -2)
        return self.out_proj(out.reshape(*out.shape[:-2], self.heads * self.value_dim)) * self.gamma

    def extra_repr(self) -> str:
        return f"dim={self.dim}, heads={self.heads}, key_dim={self.key_dim}, value_dim={self.value_dim}"
