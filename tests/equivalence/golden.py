# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Golden fixtures of the equivalence checks: SHA-256 and summaries of the outputs of the implementation that
produced the reported results.

A golden summary of a tensor holds its shape, the SHA-256 of its bytes and either 16 values at evenly spaced positions
(outputs on synthetic inputs) or four moments, the mean, standard deviation, minimum and maximum (outputs on the
medical data). Other values that depend on the medical data (slice indices, pixel counts, per-slice tallies, support
keys and the seeds and slice pairs drawn from them) are stored as the SHA-256 of their JSON form
(:func:`values_sha256`). In the environment the goldens were written in (torch version and thread count, recorded in
the file) the checks are bitwise; elsewhere the samples and moments are compared within a tolerance.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
GOLDEN = HERE.parent / "fixtures" / "equivalence_golden.json"
SAMPLES = 16
SEED = 2104
TOLERANCE = dict(rtol=1e-3, atol=1e-3)
IMAGENET = {"t": "vimesanet_t_in1k_e300.safetensors", "s": "vimesanet_s_in1k_e300.safetensors",
            "b": "vimesanet_b_in1k_e300.safetensors"}


def tensor_sha256(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def state_sha256(tensors: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(tensors.items()):
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _plain(value):
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"{type(value).__name__} is not JSON serialisable")


def values_sha256(value) -> str:
    """SHA-256 of a value's compact JSON form (NumPy scalars as Python numbers)."""
    return hashlib.sha256(json.dumps(value, separators=(",", ":"), default=_plain).encode()).hexdigest()


def moments(tensor: torch.Tensor) -> list[float]:
    """Mean, standard deviation, minimum and maximum of a tensor, in float64."""
    t = tensor.detach().cpu().double()
    return [float(t.mean()), float(t.std(unbiased=False)), float(t.min()), float(t.max())]


def summary(tensor: torch.Tensor) -> dict:
    flat = tensor.detach().cpu().reshape(-1)
    positions = torch.linspace(0, flat.numel() - 1, SAMPLES).round().long()
    return dict(shape=list(tensor.shape), sha256=tensor_sha256(tensor), sample=[float(flat[i]) for i in positions])


def environment(threads: int) -> dict:
    return dict(torch=str(torch.__version__), threads=int(threads))


def same_environment(golden: dict, threads: int | None = None) -> bool:
    environment_ = golden.get("environment", golden)
    return environment_ == environment(torch.get_num_threads() if threads is None else threads)


def check(tensor: torch.Tensor, expected: dict, exact: bool) -> None:
    assert list(tensor.shape) == expected["shape"]
    if exact:
        assert tensor_sha256(tensor) == expected["sha256"]
        return
    if "moments" in expected:
        torch.testing.assert_close(torch.tensor(moments(tensor), dtype=torch.float64),
                                   torch.tensor(expected["moments"], dtype=torch.float64), **TOLERANCE)
        return
    flat = tensor.detach().cpu().reshape(-1)
    positions = torch.linspace(0, flat.numel() - 1, SAMPLES).round().long()
    torch.testing.assert_close(flat[positions].double(), torch.tensor(expected["sample"], dtype=torch.float64),
                               **TOLERANCE)
