# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Spatial scan orders and the zero-state affine scan ``s_t = a_t s_{t-1} + u_t``.

A ViMesa direction flattens a ``[B, H, W, ...]`` map into a token sequence: ``forward`` and ``reverse`` in row-major
order, ``column`` and ``column_reverse`` in column-major order. Feature axes are never moved, and every scan has an
exact inverse.

:func:`affine_scan` evaluates the recurrence in parallel. The forward pass composes adjacent affine maps with a
logarithmic-depth Hillis-Steele scan; the backward pass solves the adjoint recurrence with a linear-work pair
reduction and saves only the decays and the output states.
"""
from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

DIRECTIONS = ("forward", "reverse", "column", "column_reverse")
ROW_PAIR = ("forward", "reverse")
COLUMN_PAIR = ("column", "column_reverse")


def _check_direction(direction: str) -> None:
    if direction not in DIRECTIONS:
        raise ValueError(f"unsupported scan direction {direction!r}; choose from {DIRECTIONS}")


def spatial_scan(x: Tensor, *, direction: str = "forward") -> Tensor:
    """Flatten ``[B, H, W, ...]`` into tokens ``[B, H*W, ...]`` in the order of ``direction``."""
    if x.ndim < 3:
        raise ValueError(f"expected [B, H, W, ...], got shape {tuple(x.shape)}")
    _check_direction(direction)
    ordered = x.transpose(1, 2) if direction.startswith("column") else x
    tokens = ordered.reshape(ordered.shape[0], ordered.shape[1] * ordered.shape[2], *ordered.shape[3:])
    return tokens.flip(1) if direction in ("reverse", "column_reverse") else tokens


def inverse_spatial_scan(tokens: Tensor, spatial_shape: Sequence[int], *, direction: str = "forward") -> Tensor:
    """Invert :func:`spatial_scan`: tokens ``[B, H*W, ...]`` back to ``[B, H, W, ...]``."""
    if len(spatial_shape) != 2:
        raise ValueError("spatial_shape must be (H, W)")
    _check_direction(direction)
    rows, cols = int(spatial_shape[0]), int(spatial_shape[1])
    if tokens.ndim < 2 or tokens.shape[1] != rows * cols:
        raise ValueError(f"{tuple(tokens.shape)} tokens do not match the spatial shape {(rows, cols)}")
    ordered = tokens.flip(1) if direction in ("reverse", "column_reverse") else tokens
    if direction.startswith("column"):
        return ordered.reshape(tokens.shape[0], cols, rows, *tokens.shape[2:]).transpose(1, 2)
    return ordered.reshape(tokens.shape[0], rows, cols, *tokens.shape[2:])


def _hillis_steele_scan(decay: Tensor, update: Tensor) -> Tensor:
    """Inclusive scan along axis 1 by composing affine maps at offsets 1, 2, 4, ..."""
    composed_decay = decay
    # a length-one sequence keeps the (zero) derivative with respect to its decay connected
    composed_update = update + decay.sum() * update.new_zeros(()) if update.shape[1] == 1 else update
    offset = 1
    while offset < update.shape[1]:
        previous_decay, previous_update = composed_decay, composed_update
        trailing_decay = previous_decay[:, offset:]
        combined_decay = trailing_decay * previous_decay[:, :-offset]
        combined_update = previous_update[:, offset:] + trailing_decay * previous_update[:, :-offset]
        composed_decay = torch.cat((previous_decay[:, :offset], combined_decay), dim=1)
        composed_update = torch.cat((previous_update[:, :offset], combined_update), dim=1)
        offset *= 2
    return composed_update


def _pair_reduction_scan(decay: Tensor, update: Tensor) -> Tensor:
    """Inclusive scan along axis 1 by balanced pair reduction (linear work, logarithmic depth)."""
    length = update.shape[1]
    if length == 1:
        return update + decay * torch.zeros_like(update)
    pairs = length // 2
    even_decay = decay[:, : 2 * pairs : 2]
    odd_decay = decay[:, 1 : 2 * pairs : 2]
    pair_decay = odd_decay * even_decay
    pair_update = update[:, 1 : 2 * pairs : 2] + odd_decay * update[:, : 2 * pairs : 2]
    odd_states = _pair_reduction_scan(pair_decay, pair_update)
    even_updates = update[:, ::2]
    even_states = torch.cat(
        (even_updates[:, :1], even_updates[:, 1:] + decay[:, 2::2] * odd_states[:, : even_updates.shape[1] - 1]),
        dim=1,
    )
    interleaved = torch.stack((even_states[:, :pairs], odd_states), dim=2).flatten(1, 2)
    if length % 2:
        interleaved = torch.cat((interleaved, even_states[:, -1:]), dim=1)
    return interleaved


class _AffineScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, decay: Tensor, update: Tensor) -> Tensor:
        states = _hillis_steele_scan(decay, update)
        ctx.save_for_backward(decay, states)
        return states

    @staticmethod
    def backward(ctx, grad_states: Tensor) -> tuple[Tensor | None, Tensor | None]:
        decay, states = ctx.saved_tensors
        # adjoint: u_t = dL/ds_t + a_{t+1} u_{t+1}, a zero-state scan of the reversed sequence
        reverse_decay = torch.cat((torch.zeros_like(decay[:, :1]), decay[:, 1:].flip(1)), dim=1)
        adjoint = _pair_reduction_scan(reverse_decay, grad_states.flip(1)).flip(1)
        grad_decay = None
        if ctx.needs_input_grad[0]:
            previous_states = torch.cat((torch.zeros_like(states[:, :1]), states[:, :-1]), dim=1)
            grad_decay = (adjoint * previous_states).sum_to_size(decay.shape)
        grad_update = adjoint if ctx.needs_input_grad[1] else None
        return grad_decay, grad_update


def affine_scan(decay: Tensor, update: Tensor) -> Tensor:
    """States ``s_t = decay_t * s_{t-1} + update_t`` along axis 1 from ``s_0 = 0``.

    ``update`` is ``[B, T, heads, ...]``; ``decay`` has the same rank and leading three axes and broadcasts over the
    trailing ones. Half-precision inputs are computed in FP32.
    """
    if update.ndim < 3 or decay.ndim != update.ndim:
        raise ValueError("decay and update must have equal rank >= 3")
    if decay.shape[:3] != update.shape[:3]:
        raise ValueError("decay and update must share the batch, token and head axes")
    if update.shape[1] < 1:
        raise ValueError("the token axis must be non-empty")
    if any(a not in (1, b) for a, b in zip(decay.shape[3:], update.shape[3:], strict=True)):
        raise ValueError("the trailing axes of decay must broadcast over update")
    if decay.device != update.device or decay.dtype != update.dtype:
        raise ValueError("decay and update must share dtype and device")
    if not update.is_floating_point():
        raise ValueError("affine_scan needs floating-point inputs")
    dtype = update.dtype
    working = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
    return _AffineScan.apply(decay.to(working), update.to(working)).to(dtype)
