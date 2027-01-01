# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Fixed-step conjugate gradient for the per-token Mesa systems ``(H_t + diag(lambda)) x = q_t``.

The solver starts from the Jacobi estimate ``b / diag(A)`` and runs exactly ``steps`` iterations. ``A`` and ``b`` are
normalised by detached per-system maxima, so no absolute epsilon alters a curvature or residual ratio; systems whose
relative residual falls below ``rtol`` (default ``8 * eps``) or whose curvature is not positive stop updating, through
masks rather than host-side branches. Gradients follow the unrolled iterations. ``steps = 0`` returns ``b`` itself:
the Mesa layer without its solve (gated linear attention).

:func:`conjugate_gradient` takes dense matrices; :func:`conjugate_gradient_operator` takes the matrix as a function
and its diagonal, for the chunked execution, where the per-token matrices are never formed. For a symmetric positive
definite ``A`` the largest absolute entry is a diagonal one, so the operator form scales by the largest diagonal entry
and the two forms agree up to rounding.
"""
from __future__ import annotations

import math
from collections.abc import Callable

import torch
from torch import Tensor


def _matvec(matrix: Tensor, vector: Tensor) -> Tensor:
    return torch.matmul(matrix, vector.unsqueeze(-1)).squeeze(-1)


def _iterate(apply_a: Callable[[Tensor], Tensor], diagonal: Tensor, b: Tensor, steps: int, tolerance: float) -> Tensor:
    """Masked CG on the normalised system from the Jacobi start; returns the normalised solution."""
    valid_diagonal = (diagonal > 0).all(dim=-1, keepdim=True)
    safe_diagonal = torch.where(diagonal > 0, diagonal, torch.ones_like(diagonal))
    solution = b / safe_diagonal
    residual = b - apply_a(solution)
    residual_sq = residual.square().sum(dim=-1, keepdim=True)
    threshold_sq = tolerance**2 * b.square().sum(dim=-1, keepdim=True)
    active = (residual_sq > threshold_sq) & valid_diagonal
    direction = torch.where(active, residual, torch.zeros_like(residual))
    for _ in range(steps):
        product = apply_a(direction)
        curvature = (direction * product).sum(dim=-1, keepdim=True)
        usable = active & (curvature > 0) & torch.isfinite(curvature)
        # select safe numerators and denominators before dividing: torch.where evaluates both branches
        alpha = torch.where(usable, residual_sq, torch.zeros_like(residual_sq)) / torch.where(
            usable, curvature, torch.ones_like(curvature)
        )
        solution = solution + alpha * direction
        residual = residual - alpha * product
        next_residual_sq = residual.square().sum(dim=-1, keepdim=True)
        next_active = usable & (next_residual_sq > threshold_sq)
        beta = torch.where(next_active, next_residual_sq, torch.zeros_like(next_residual_sq)) / torch.where(
            next_active, residual_sq, torch.ones_like(residual_sq)
        )
        direction = torch.where(next_active, residual + beta * direction, torch.zeros_like(direction))
        residual_sq, active = next_residual_sq, next_active
    return solution


def _tolerance(dtype: torch.dtype, rtol: float | None) -> float:
    tolerance = 8 * torch.finfo(dtype).eps if rtol is None else float(rtol)
    if not math.isfinite(tolerance) or not 0 <= tolerance < 1:
        raise ValueError("rtol must be finite and in [0, 1)")
    return tolerance


def _check_steps(steps: int) -> None:
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 0:
        raise ValueError("steps must be a non-negative integer")


def conjugate_gradient(matrix: Tensor, rhs: Tensor, *, steps: int, rtol: float | None = None) -> Tensor:
    """Solve ``matrix @ x = rhs`` for a batch of SPD systems with ``steps`` CG iterations.

    ``matrix`` is ``[..., d, d]`` and ``rhs`` ``[..., d]``, both FP32 or both FP64.
    """
    _check_steps(steps)
    if matrix.ndim < 2 or matrix.shape[-1] != matrix.shape[-2]:
        raise ValueError("matrix must be square")
    if rhs.ndim < 1 or matrix.shape[:-2] != rhs.shape[:-1] or matrix.shape[-1] != rhs.shape[-1]:
        raise ValueError("matrix and rhs batch dimensions are incompatible")
    if matrix.shape[-1] == 0:
        raise ValueError("systems must have positive dimension")
    if matrix.dtype not in (torch.float32, torch.float64) or rhs.dtype != matrix.dtype:
        raise ValueError("conjugate_gradient needs matching FP32 or FP64 matrix and rhs")
    if matrix.device != rhs.device:
        raise ValueError("matrix and rhs must be on the same device")
    tolerance = _tolerance(matrix.dtype, rtol)
    with torch.autocast(device_type=matrix.device.type, enabled=False):
        if steps == 0:
            return rhs
        matrix_scale = matrix.detach().abs().amax(dim=(-2, -1), keepdim=True)
        matrix_scale = matrix_scale.clamp_min(torch.finfo(matrix.dtype).tiny)
        rhs_scale = rhs.detach().abs().amax(dim=-1, keepdim=True)
        rhs_scale = torch.where(rhs_scale > 0, rhs_scale, torch.ones_like(rhs_scale))
        a = matrix / matrix_scale
        b = rhs / rhs_scale
        restore = rhs_scale / matrix_scale.squeeze(-1)
        diagonal = torch.diagonal(a, dim1=-2, dim2=-1)
        solution = _iterate(lambda x: _matvec(a, x), diagonal, b, steps, tolerance)
        return solution * restore


def conjugate_gradient_operator(apply_a: Callable[[Tensor], Tensor], diagonal: Tensor, rhs: Tensor, *, steps: int,
                                rtol: float | None = None) -> Tensor:
    """:func:`conjugate_gradient` with the matrix given as ``apply_a(x) = A x`` and its diagonal ``[..., d]``."""
    _check_steps(steps)
    tolerance = _tolerance(rhs.dtype, rtol)
    if steps == 0:
        return rhs
    matrix_scale = diagonal.detach().amax(dim=-1, keepdim=True).clamp_min(torch.finfo(rhs.dtype).tiny)
    rhs_scale = rhs.detach().abs().amax(dim=-1, keepdim=True)
    rhs_scale = torch.where(rhs_scale > 0, rhs_scale, torch.ones_like(rhs_scale))

    def apply_scaled(x: Tensor) -> Tensor:
        return apply_a(x) / matrix_scale

    b = rhs / rhs_scale
    restore = rhs_scale / matrix_scale
    solution = _iterate(apply_scaled, diagonal / matrix_scale, b, steps, tolerance)
    return solution * restore
