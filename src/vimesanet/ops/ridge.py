# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""The exact ridge solve ``W = G A^{-1}`` of the support reads, for a batch of symmetric positive definite ``A``.

The reads form ``A`` and ``G`` in FP64 and solve in FP64. On CPU and GPU the solve is a Cholesky factorisation
(``cholesky_ex``; a failed factorisation yields NaN instead of a host synchronisation) followed by ``cholesky_solve``.
On an XLA device (TPU) it is :class:`XLASolve`: Cholesky and two triangular solves, operations the compiler lowers to
the device, with the backward written out. Both compute the same quantity; they agree up to rounding.
"""
from __future__ import annotations

import torch
from torch import Tensor


def cholesky_or_nan(matrix: Tensor) -> Tensor:
    """Lower Cholesky factor of a batch of SPD matrices; NaN where the factorisation fails (no host sync)."""
    factor, info = torch.linalg.cholesky_ex(matrix)
    return torch.where((info == 0)[..., None, None], factor, factor.new_tensor(float("nan")))


def _solve_right(b: Tensor, chol: Tensor) -> Tensor:
    """``B A^{-1}`` for ``A = L L^T`` by two triangular solves."""
    y = torch.triangular_solve(b.transpose(-1, -2), chol, upper=False).solution
    return torch.triangular_solve(y, chol, upper=False, transpose=True).solution.transpose(-1, -2)


class XLASolve(torch.autograd.Function):
    """``W = G A^{-1}`` with device-lowerable operations and the gradients ``dG = dW A^{-1}``,
    ``dA = -sym(W^T dG)`` (``A`` read as symmetric). A matrix that is not positive definite gives NaN."""

    @staticmethod
    def forward(ctx, g: Tensor, a: Tensor) -> Tensor:
        chol = torch.cholesky(a)
        w = _solve_right(g, chol)
        ctx.save_for_backward(chol, w)
        return w

    @staticmethod
    def backward(ctx, grad_w: Tensor) -> tuple[Tensor, Tensor]:
        chol, w = ctx.saved_tensors
        grad_g = _solve_right(grad_w, chol)
        m = w.transpose(-1, -2) @ grad_g
        return grad_g, -0.5 * (m + m.transpose(-1, -2))


def ridge_solve(g: Tensor, a: Tensor) -> Tensor:
    """``g @ a^{-1}`` for ``g`` ``[..., m, d]`` and SPD ``a`` ``[..., d, d]`` (batch axes broadcast)."""
    if a.device.type == "xla":
        return XLASolve.apply(g, a)
    return torch.cholesky_solve(g.transpose(-1, -2), cholesky_or_nan(a)).transpose(-1, -2)
