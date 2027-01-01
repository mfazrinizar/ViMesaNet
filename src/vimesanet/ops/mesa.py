# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""The Mesa recurrence on token sequences.

For tokens ``t = 1..T`` of one head, with write gate ``beta_t >= 0``, forget gate ``gamma_t in [0, 1]`` and a
positive diagonal prior ``Lambda``::

    G_t = gamma_t G_{t-1} + beta_t v_t k_t^T        (d_v x d_k)
    H_t = gamma_t H_{t-1} + beta_t k_t k_t^T        (d_k x d_k)
    y_t = G_t (H_t + Lambda)^{-1} q_t

``y_t`` is the prediction at ``q_t`` of the forgetting-weighted ridge regression of the values on the keys seen so far
(the Mesa layer). The solve uses ``cg_steps`` iterations of :func:`~vimesanet.ops.solvers.conjugate_gradient`;
``cg_steps = 0`` reads ``G_t q_t`` (gated linear attention).

Two executions of the same operator:

- ``scan`` materialises every ``G_t`` and ``H_t`` with :func:`~vimesanet.ops.scan.affine_scan` and solves the
  per-token systems in a batch (CPU and GPU);
- ``chunked`` never forms per-token states (:mod:`vimesanet.ops.chunked`; TPU). It equals ``scan`` up to summation
  order.

Reduced-precision inputs are computed in FP32 with autocast disabled; FP64 inputs stay FP64. Every call starts from
zero states.
"""
from __future__ import annotations

import torch
from torch import Tensor

from .chunked import chunked_mesa
from .scan import affine_scan
from .solvers import conjugate_gradient

BACKENDS = ("scan", "chunked")
DEFAULT_CHUNK_SIZE = 64


def _scan_mesa(q: Tensor, k: Tensor, v: Tensor, beta: Tensor, gamma: Tensor, regularizer: Tensor, *,
               cg_steps: int) -> Tensor:
    gate = beta.unsqueeze(-1)
    decay = gamma.unsqueeze(-1)
    g_update = gate * (v.unsqueeze(-1) * k.unsqueeze(-2))
    h_update = gate * (k.unsqueeze(-1) * k.unsqueeze(-2))
    g_states = affine_scan(decay, g_update)
    h_states = affine_scan(decay, h_update)
    system = h_states + regularizer.unsqueeze(1)
    corrected_query = conjugate_gradient(system, q, steps=cg_steps)
    return torch.matmul(g_states, corrected_query.unsqueeze(-1)).squeeze(-1)


def mesa_sequence(query: Tensor, key: Tensor, value: Tensor, beta: Tensor, gamma: Tensor, lambda_diag: Tensor, *,
                  cg_steps: int = 3, backend: str = "scan", chunk_size: int = DEFAULT_CHUNK_SIZE) -> Tensor:
    """The Mesa read ``[B, T, heads, d_v]``.

    Args:
        query, key: ``[B, T, heads, d_k]``.
        value: ``[B, T, heads, d_v]``.
        beta, gamma: write and forget gates, ``[B, T, heads]`` or ``[B, T, heads, 1]``.
        lambda_diag: the prior's diagonal, ``[heads, d_k]``, strictly positive.
        cg_steps: conjugate-gradient iterations of each solve.
        backend: ``scan`` or ``chunked``.
        chunk_size: tokens per chunk of the ``chunked`` backend.
    """
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError("query, key and value must be [B, T, heads, d]")
    if query.shape != key.shape:
        raise ValueError("query and key must have identical shapes")
    if value.shape[:3] != query.shape[:3]:
        raise ValueError("value must share the batch, token and head axes of the query")
    batch, length, heads, head_dim = query.shape
    if beta.shape == (batch, length, heads):
        beta = beta.unsqueeze(-1)
    if gamma.shape == (batch, length, heads):
        gamma = gamma.unsqueeze(-1)
    if beta.shape != (batch, length, heads, 1) or gamma.shape != (batch, length, heads, 1):
        raise ValueError("beta and gamma must be [B, T, heads] or [B, T, heads, 1]")
    if lambda_diag.shape != (heads, head_dim):
        raise ValueError("lambda_diag must be [heads, d_k]")
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, not {backend!r}")
    if not isinstance(cg_steps, int) or isinstance(cg_steps, bool) or cg_steps < 0:
        raise ValueError("cg_steps must be a non-negative integer")
    if not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    if length < 1:
        raise ValueError("the token axis must be non-empty")

    input_dtype = query.dtype
    state_dtype = torch.float32 if input_dtype in (torch.float16, torch.bfloat16) else input_dtype
    q, k, v = query.to(state_dtype), key.to(state_dtype), value.to(state_dtype)
    beta, gamma = beta.to(state_dtype), gamma.to(state_dtype)
    # an enclosing autocast region could still downcast the solves and the read
    with torch.autocast(device_type=query.device.type, enabled=False):
        if backend == "scan":
            regularizer = torch.diag_embed(lambda_diag.to(state_dtype)).unsqueeze(0)
            output = _scan_mesa(q, k, v, beta, gamma, regularizer, cg_steps=cg_steps)
        else:
            output = chunked_mesa(q, k, v, beta, gamma, lambda_diag.to(state_dtype), cg_steps=cg_steps,
                                  chunk_size=chunk_size)
    return output.to(input_dtype)
