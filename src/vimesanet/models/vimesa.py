# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""ViMesa: the non-causal 2-D operator built from the Mesa layer.

A ViMesa module reads a feature map along a pair of opposite raster scans over the whole map: row-major order and
its reverse (the row pair), or column-major order and its reverse (the column pair). Each scan runs the Mesa
recurrence (:func:`vimesanet.ops.mesa.mesa_sequence`) from its own zero state, so every token reads a ridge regression
fitted on the tokens before it in one order and on the tokens after it in the other. The two scans share their
parameters: the ridge prior ``Lambda = softplus(raw_lambda) + lambda_min`` per head and key dimension, and a per-head
RMS normalisation of the read. The output is the mean of the two scans.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Iterator

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..layers.norms import HeadRMSNorm
from ..ops.mesa import BACKENDS, DEFAULT_CHUNK_SIZE, mesa_sequence
from ..ops.scan import COLUMN_PAIR, ROW_PAIR, inverse_spatial_scan, spatial_scan


class ViMesa(nn.Module):
    """The ViMesa operator on ``[B, H, W, heads, d]`` queries, keys and values with ``[B, H, W, heads, 1]`` gates.

    Args:
        heads, head_dim: query/key heads and their width ``d_k``.
        value_dim: value width ``d_v`` (default ``head_dim``).
        directions: ``("forward", "reverse")`` (rows) or ``("column", "column_reverse")`` (columns).
        cg_steps: conjugate-gradient iterations per solve.
        lambda_min, lambda_init: floor and initial value of the ridge prior.
        backend, chunk_size: execution of the recurrence (``scan`` or ``chunked``; see :func:`set_mesa_backend`).
    """

    def __init__(self, heads: int, head_dim: int, *, value_dim: int | None = None,
                 directions: Iterable[str] = ROW_PAIR, cg_steps: int = 3, lambda_min: float = 0.25,
                 lambda_init: float = 1.0, backend: str = "scan", chunk_size: int = DEFAULT_CHUNK_SIZE) -> None:
        super().__init__()
        directions = tuple(directions)
        if directions not in (ROW_PAIR, COLUMN_PAIR):
            raise ValueError(f"directions must be {ROW_PAIR} or {COLUMN_PAIR}, not {directions}")
        if not 0.0 < lambda_min < lambda_init:
            raise ValueError("need 0 < lambda_min < lambda_init")
        self.heads, self.head_dim = int(heads), int(head_dim)
        self.value_dim = int(value_dim) if value_dim is not None else self.head_dim
        self.directions = directions
        self.cg_steps = int(cg_steps)
        self.lambda_min, self.lambda_init = float(lambda_min), float(lambda_init)
        self.raw_lambda = nn.Parameter(
            torch.full((self.heads, self.head_dim), math.log(math.expm1(self.lambda_init - self.lambda_min))))
        self.output_norm = HeadRMSNorm(self.heads, self.value_dim)
        self.backend, self.chunk_size = "scan", DEFAULT_CHUNK_SIZE
        self.set_backend(backend, chunk_size)

    @property
    def lambda_diag(self) -> Tensor:
        return F.softplus(self.raw_lambda) + self.lambda_min

    def set_backend(self, backend: str, chunk_size: int = DEFAULT_CHUNK_SIZE) -> None:
        if backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}, not {backend!r}")
        if not isinstance(chunk_size, int) or chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer")
        self.backend, self.chunk_size = backend, chunk_size

    def _read(self, query: Tensor, key: Tensor, value: Tensor, beta: Tensor, gamma: Tensor) -> Tensor:
        return mesa_sequence(query, key, value, beta, gamma, self.lambda_diag, cg_steps=self.cg_steps,
                             backend=self.backend, chunk_size=self.chunk_size)

    def forward(self, query: Tensor, key: Tensor, value: Tensor, beta: Tensor, gamma: Tensor) -> Tensor:
        if query.ndim != 5:
            raise ValueError("ViMesa inputs must be [B, H, W, heads, d]")
        spatial_shape = query.shape[1:3]
        restored: list[Tensor] = []
        if self.backend == "scan":
            for direction in self.directions:
                tokens = (spatial_scan(t, direction=direction) for t in (query, key, value, beta, gamma))
                output = self.output_norm(self._read(*tokens))
                restored.append(inverse_spatial_scan(output, spatial_shape, direction=direction))
        else:
            # both directions in one call, stacked along the batch
            batch = query.shape[0]

            def stacked(x: Tensor) -> Tensor:
                return torch.cat([spatial_scan(x, direction=direction) for direction in self.directions], dim=0)

            output = self.output_norm(self._read(stacked(query), stacked(key), stacked(value), stacked(beta),
                                                 stacked(gamma)))
            for part, direction in zip(output.split(batch, dim=0), self.directions, strict=True):
                restored.append(inverse_spatial_scan(part, spatial_shape, direction=direction))
        return torch.stack(restored, dim=0).mean(dim=0)

    def extra_repr(self) -> str:
        return (f"heads={self.heads}, head_dim={self.head_dim}, value_dim={self.value_dim}, "
                f"directions={self.directions}, cg_steps={self.cg_steps}, backend={self.backend!r}")


def vimesa_modules(model: nn.Module) -> Iterator[ViMesa]:
    return (module for module in model.modules() if isinstance(module, ViMesa))


def set_mesa_backend(model: nn.Module, backend: str, chunk_size: int = DEFAULT_CHUNK_SIZE) -> int:
    """Switch every ViMesa operator of ``model`` to ``backend`` (``scan`` or ``chunked``); returns how many.

    Parameters and state-dict keys are unaffected. ``scan`` is the CPU and GPU execution; ``chunked`` suits TPUs.
    """
    count = 0
    for module in vimesa_modules(model):
        module.set_backend(backend, chunk_size)
        count += 1
    return count
