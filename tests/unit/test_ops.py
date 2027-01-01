# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
from __future__ import annotations

import warnings

import pytest
import torch

from vimesanet.ops import (
    DIRECTIONS,
    affine_scan,
    conjugate_gradient,
    conjugate_gradient_operator,
    inverse_spatial_scan,
    mesa_sequence,
    ridge_solve,
    spatial_scan,
)
from vimesanet.ops.ridge import XLASolve, cholesky_or_nan


def sequential_scan(decay: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
    state, states = torch.zeros_like(update[:, 0]), []
    for t in range(update.shape[1]):
        state = decay[:, t] * state + update[:, t]
        states.append(state)
    return torch.stack(states, dim=1)


def spd(batch: int, d: int, generator: torch.Generator) -> torch.Tensor:
    x = torch.randn(batch, d, d, generator=generator, dtype=torch.float64)
    return x @ x.transpose(-1, -2) + d * torch.eye(d, dtype=torch.float64)


def test_spatial_scan_orders_and_inverse():
    x = torch.arange(6).reshape(1, 2, 3)
    assert spatial_scan(x, direction="forward").tolist() == [[0, 1, 2, 3, 4, 5]]
    assert spatial_scan(x, direction="reverse").tolist() == [[5, 4, 3, 2, 1, 0]]
    assert spatial_scan(x, direction="column").tolist() == [[0, 3, 1, 4, 2, 5]]
    assert spatial_scan(x, direction="column_reverse").tolist() == [[5, 2, 4, 1, 3, 0]]
    y = torch.randn(2, 4, 5, 3, 2)
    for direction in DIRECTIONS:
        assert torch.equal(inverse_spatial_scan(spatial_scan(y, direction=direction), (4, 5), direction=direction), y)
    with pytest.raises(ValueError):
        spatial_scan(y, direction="diagonal")


@pytest.mark.parametrize("length", [1, 2, 5, 8, 13])
def test_affine_scan_matches_sequential_recurrence(length):
    g = torch.Generator().manual_seed(length)
    decay = torch.rand(2, length, 3, 1, 1, generator=g, dtype=torch.float64)
    update = torch.randn(2, length, 3, 4, 2, generator=g, dtype=torch.float64)
    torch.testing.assert_close(affine_scan(decay, update), sequential_scan(decay, update), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("length", [1, 6, 11])
def test_affine_scan_gradients_match_autograd_of_the_recurrence(length):
    g = torch.Generator().manual_seed(10 + length)
    decay = torch.rand(2, length, 3, 1, 1, generator=g, dtype=torch.float64, requires_grad=True)
    update = torch.randn(2, length, 3, 4, 2, generator=g, dtype=torch.float64, requires_grad=True)
    weight = torch.randn(2, length, 3, 4, 2, generator=g, dtype=torch.float64)
    got = torch.autograd.grad((affine_scan(decay, update) * weight).sum(), (decay, update))
    want = torch.autograd.grad((sequential_scan(decay, update) * weight).sum(), (decay, update))
    for a, b in zip(got, want, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-10)


def test_conjugate_gradient_converges_and_keeps_the_zero_step_control():
    g = torch.Generator().manual_seed(0)
    a, b = spd(5, 6, g), torch.randn(5, 6, generator=g, dtype=torch.float64)
    assert conjugate_gradient(a, b, steps=0) is b
    exact = torch.linalg.solve(a, b.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(conjugate_gradient(a, b, steps=12), exact, rtol=1e-8, atol=1e-8)
    # the per-system normalisation makes the solver invariant to the scale of the system
    torch.testing.assert_close(conjugate_gradient(1e6 * a, 1e-3 * b, steps=12), 1e-9 * exact, rtol=1e-7, atol=1e-16)
    zero = conjugate_gradient(a, torch.zeros_like(b), steps=3)
    assert torch.isfinite(zero).all() and not zero.any()


def test_operator_form_matches_dense_form():
    g = torch.Generator().manual_seed(1)
    a, b = spd(4, 5, g), torch.randn(4, 5, generator=g, dtype=torch.float64)
    a = a / a.diagonal(dim1=-2, dim2=-1).amax(-1, keepdim=True)[..., None]
    dense = conjugate_gradient(a, b, steps=3)
    operator = conjugate_gradient_operator(lambda x: (a @ x.unsqueeze(-1)).squeeze(-1),
                                           a.diagonal(dim1=-2, dim2=-1), b, steps=3)
    torch.testing.assert_close(operator, dense, rtol=1e-10, atol=1e-12)


def reference_mesa(q, k, v, beta, gamma, lam, cg_steps):
    """The Mesa recurrence token by token."""
    batch, length, heads, d = q.shape
    g_state = torch.zeros(batch, heads, v.shape[-1], d, dtype=q.dtype)
    h_state = torch.zeros(batch, heads, d, d, dtype=q.dtype)
    outputs = []
    for t in range(length):
        b, c = beta[:, t, :, :, None], gamma[:, t, :, :, None]
        g_state = c * g_state + b * (v[:, t].unsqueeze(-1) * k[:, t].unsqueeze(-2))
        h_state = c * h_state + b * (k[:, t].unsqueeze(-1) * k[:, t].unsqueeze(-2))
        x = conjugate_gradient(h_state + torch.diag_embed(lam), q[:, t], steps=cg_steps)
        outputs.append((g_state @ x.unsqueeze(-1)).squeeze(-1))
    return torch.stack(outputs, dim=1)


def mesa_inputs(length: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    shape = (2, length, 3)
    q = torch.nn.functional.normalize(torch.randn(*shape, 4, generator=g, dtype=torch.float64), dim=-1)
    k = torch.nn.functional.normalize(torch.randn(*shape, 4, generator=g, dtype=torch.float64), dim=-1)
    v = torch.randn(*shape, 5, generator=g, dtype=torch.float64)
    beta = torch.rand(*shape, 1, generator=g, dtype=torch.float64)
    gamma = torch.rand(*shape, 1, generator=g, dtype=torch.float64)
    lam = 0.25 + torch.rand(3, 4, generator=g, dtype=torch.float64)
    return q, k, v, beta, gamma, lam


@pytest.mark.parametrize("cg_steps", [0, 3])
def test_scan_execution_matches_token_by_token_recurrence(cg_steps):
    q, k, v, beta, gamma, lam = mesa_inputs(9)
    got = mesa_sequence(q, k, v, beta, gamma, lam, cg_steps=cg_steps)
    torch.testing.assert_close(got, reference_mesa(q, k, v, beta, gamma, lam, cg_steps), rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("cg_steps,length,chunk", [(0, 10, 4), (3, 10, 4), (3, 16, 16), (3, 7, 64)])
def test_chunked_execution_matches_scan_execution(cg_steps, length, chunk):
    q, k, v, beta, gamma, lam = mesa_inputs(length, seed=length)
    scan = mesa_sequence(q, k, v, beta, gamma, lam, cg_steps=cg_steps)
    chunked = mesa_sequence(q, k, v, beta, gamma, lam, cg_steps=cg_steps, backend="chunked", chunk_size=chunk)
    torch.testing.assert_close(chunked, scan, rtol=1e-9, atol=1e-9)


def test_mesa_sequence_keeps_reduced_precision_outputs_in_their_dtype():
    q, k, v, beta, gamma, lam = (t.float() for t in mesa_inputs(5))
    out = mesa_sequence(q.bfloat16(), k.bfloat16(), v.bfloat16(), beta.bfloat16(), gamma.bfloat16(), lam)
    assert out.dtype == torch.bfloat16 and torch.isfinite(out.float()).all()


def test_ridge_solve_and_device_form():
    g = torch.Generator().manual_seed(2)
    a = spd(3, 5, g).requires_grad_(True)
    b = torch.randn(3, 4, 5, generator=g, dtype=torch.float64, requires_grad=True)
    w = ridge_solve(b, a)
    torch.testing.assert_close(w @ a, b, rtol=1e-10, atol=1e-10)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")              # the device form uses torch.cholesky and triangular_solve
        w_device = XLASolve.apply(b, a)
    torch.testing.assert_close(w_device, w, rtol=1e-10, atol=1e-10)
    weight = torch.randn(3, 4, 5, generator=g, dtype=torch.float64)
    got = torch.autograd.grad((w_device * weight).sum(), (b, a))
    want = torch.autograd.grad((w * weight).sum(), (b, a))
    torch.testing.assert_close(got[0], want[0], rtol=1e-9, atol=1e-9)
    symmetric = 0.5 * (want[1] + want[1].transpose(-1, -2))
    torch.testing.assert_close(got[1], symmetric, rtol=1e-9, atol=1e-9)
    not_spd = -torch.eye(3, dtype=torch.float64)
    assert torch.isnan(cholesky_or_nan(not_spd)).all()
