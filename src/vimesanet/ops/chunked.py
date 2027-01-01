# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# Modified from Mamba (mamba_ssm/modules/ssd_minimal.py): the stable segment sum and the chunked
# decomposition (intra-chunk decay matrix, states at chunk boundaries, decay across chunks), applied to the
# Mesa layer's key and value states and to its conjugate-gradient products.
# ------------------------------------------------------------------------
# Mamba
# Copyright (c) 2024, Albert Gu and Tri Dao. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Chunked execution of the Mesa recurrence: the operator of :func:`vimesanet.ops.mesa.mesa_sequence` without
per-token states, as dense matrix products (suited to TPUs and other matrix engines).

Per batch element and head, with ``d(t <- s) = prod_{r=s+1..t} gamma_r`` for ``s <= t``::

    H_t x = sum_s d(t <- s) beta_s k_s (k_s . x),    G_t x = sum_s d(t <- s) beta_s v_s (k_s . x),

so ``H_t x_t`` over all ``t`` is a gated linear-attention pass with queries ``x_t``, keys ``k_s`` and values ``k_s``
(``v_s`` for ``G``). The sequence is cut into chunks of ``chunk_size`` tokens: inside a chunk a pass is two matrix
products through the chunk's decay matrix; across chunks the ``d x d`` states exist only at chunk boundaries. Every
CG product ``A_t p_t = H_t p_t + lambda p_t`` is one such pass, the Jacobi diagonal ``diag(H_t)`` is one pass with
``k * k`` as values, and the read ``y_t = G_t x_t`` one pass with ``v`` as values.

The result equals the scan execution up to summation order. Gamma is clamped below at the dtype's smallest normal
number before its logarithm.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.nn import functional as F

from .solvers import conjugate_gradient_operator


def segment_sum(x: Tensor) -> Tensor:
    """``[..., L]`` to ``[..., L, L]``: entry ``(t, s)`` is ``sum_{r=s+1..t} x_r`` for ``s <= t`` (0 on the
    diagonal) and ``-inf`` above it, summed directly (no difference of prefix sums)."""
    length = x.shape[-1]
    strictly_lower = torch.ones(length, length, dtype=torch.bool, device=x.device).tril(-1)
    lower = torch.ones(length, length, dtype=torch.bool, device=x.device).tril(0)
    expanded = x.unsqueeze(-1).expand(*x.shape, length).masked_fill(~strictly_lower, 0.0)
    return torch.cumsum(expanded, dim=-2).masked_fill(~lower, float("-inf"))


class _ChunkedSystems:
    """What every pass of one call shares: chunked keys and values, the intra-chunk decay matrix and the states
    entering each chunk. Tensors are ``[B, heads, chunks, c, ...]``."""

    def __init__(self, k: Tensor, v: Tensor, beta: Tensor, log_gamma: Tensor, need_h: bool) -> None:
        self.k, self.v = k, v
        segment = segment_sum(log_gamma)
        self.intra = torch.exp(segment) * beta.unsqueeze(-2)                         # d(t <- s) beta_s
        self.start = torch.exp(torch.cumsum(log_gamma, dim=-1)).unsqueeze(-1)        # entering state -> t
        self.enter_h = self.enter_g = None
        if k.shape[2] > 1:
            to_end = self.intra[..., -1, :]                                          # d(end <- s) beta_s
            across = torch.exp(segment_sum(log_gamma.sum(dim=-1)))                   # end of chunk j -> end of i
            u_g = torch.einsum("bhncv,bhnc,bhncd->bhnvd", v, to_end, k)
            self.enter_g = self._entering(torch.einsum("bhij,bhjvd->bhivd", across, u_g))
            if need_h:
                u_h = torch.einsum("bhncd,bhnc,bhnce->bhnde", k, to_end, k)
                self.enter_h = self._entering(torch.einsum("bhij,bhjde->bhide", across, u_h))

    @staticmethod
    def _entering(end_states: Tensor) -> Tensor:
        """States at chunk ends to states entering each chunk (zero for the first)."""
        return F.pad(end_states[:, :, :-1], (0, 0, 0, 0, 1, 0))

    def _pass(self, x: Tensor, values: Tensor, entering: Tensor | None) -> Tensor:
        scores = torch.einsum("bhntd,bhnsd->bhnts", x, self.k) * self.intra
        out = torch.einsum("bhnts,bhnsv->bhntv", scores, values)
        if entering is not None:
            out = out + self.start * torch.einsum("bhnvd,bhntd->bhntv", entering, x)
        return out

    def h(self, x: Tensor) -> Tensor:
        return self._pass(x, self.k, self.enter_h)

    def g(self, x: Tensor) -> Tensor:
        return self._pass(x, self.v, self.enter_g)

    def h_diagonal(self) -> Tensor:
        out = torch.einsum("bhnts,bhnsd->bhntd", self.intra, self.k * self.k)
        if self.enter_h is not None:
            out = out + self.start * torch.diagonal(self.enter_h, dim1=-2, dim2=-1).unsqueeze(-2)
        return out


def chunked_mesa(q: Tensor, k: Tensor, v: Tensor, beta: Tensor, gamma: Tensor, lambda_diag: Tensor, *, cg_steps: int,
                 chunk_size: int) -> Tensor:
    """The Mesa read ``[B, T, heads, d_v]`` of validated ``[B, T, heads, d]`` inputs (gates ``[B, T, heads, 1]``)."""
    batch, length, heads, _ = q.shape
    c = min(chunk_size, length)
    n = math.ceil(length / c)
    pad = n * c - length
    beta, gamma = beta.squeeze(-1), gamma.squeeze(-1)
    log_gamma = torch.log(gamma.clamp_min(torch.finfo(gamma.dtype).tiny))
    if pad:   # appended tokens cannot reach earlier outputs, and beta 0 makes them inert
        q, k, v = (F.pad(x, (0, 0, 0, 0, 0, pad)) for x in (q, k, v))
        beta, log_gamma = (F.pad(x, (0, 0, 0, pad)) for x in (beta, log_gamma))

    def chunks(x: Tensor) -> Tensor:
        return x.permute(0, 2, 1, 3).reshape(batch, heads, n, c, x.shape[-1])

    qc, kc, vc = chunks(q), chunks(k), chunks(v)
    bc, gc = (x.permute(0, 2, 1).reshape(batch, heads, n, c) for x in (beta, log_gamma))
    systems = _ChunkedSystems(kc, vc, bc, gc, need_h=cg_steps > 0)
    if cg_steps == 0:
        corrected = qc
    else:
        regularizer = lambda_diag.reshape(1, heads, 1, 1, -1)
        diagonal = systems.h_diagonal() + regularizer

        def apply_a(x: Tensor) -> Tensor:
            return systems.h(x) + regularizer * x

        corrected = conjugate_gradient_operator(apply_a, diagonal, qc, steps=cg_steps)
    out = systems.g(corrected)
    return out.reshape(batch, heads, n * c, -1)[:, :, :length].permute(0, 2, 1, 3)
