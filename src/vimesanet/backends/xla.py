# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Cloud TPU execution through PyTorch/XLA (``pip install vimesanet[xla]``).

The model code is the same on every device. On an XLA device two operators take their device form:

- the Mesa recurrence runs chunked (:mod:`vimesanet.ops.chunked`), selected here by :func:`prepare_model`;
- the ridge solve of the support reads runs as Cholesky and triangular solves on the device
  (:class:`vimesanet.ops.ridge.XLASolve`), selected automatically by the tensors' device.

Both compute the same quantities as the CPU and GPU forms, up to rounding. FP32 matrix products run at the highest
XLA precision; the reads keep their FP64 sums and solves.
"""
from __future__ import annotations

import torch
from torch import nn

from ..models.vimesa import set_mesa_backend

DEFAULT_MESA_CHUNK = 64


def device() -> torch.device:
    """This process's XLA device."""
    import torch_xla

    return torch_xla.device()


def set_matmul_precision(level: str = "highest") -> None:
    import torch_xla.backends

    torch_xla.backends.set_mat_mul_precision(level)


def seed(value: int, xla_device: torch.device | None = None) -> None:
    """Seed the XLA device's generator (stochastic depth draws on the device); ``torch.manual_seed`` does not."""
    import torch_xla.core.xla_model as xm

    xm.set_rng_state(int(value), device=str(xla_device if xla_device is not None else device()))


def sync() -> None:
    """Execute the pending graph (a step boundary)."""
    import torch_xla

    torch_xla.sync()


def prepare_model(model: nn.Module, *, mesa_chunk: int = DEFAULT_MESA_CHUNK,
                  matmul_precision: str = "highest") -> nn.Module:
    """Switch ``model``'s ViMesa operators to the chunked execution and set the matrix-product precision; returns the
    model (move it to :func:`device` afterwards)."""
    set_mesa_backend(model, "chunked", mesa_chunk)
    set_matmul_precision(matmul_precision)
    return model
