# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Intensity normalisation of the prepared volumes, as the model reads them.

- MR (CHAOST2, CMR) and a CT volume read as a cross-domain target: the per-volume z-score in float32.
- CT in-domain (SABS): ``(x - mean) / std`` with the mean and standard deviation of the fold's training volumes.
Both are followed by the ``[:256, :256]`` crop (SABS volumes are stored at 257 x 257).

Summation order. A float32 or float64 sum is not associative, and NumPy changed the order of its full-array reductions
in version 2.3. The adaptation seeds hash the support slice's float32 bytes, so a last-bit difference in a mean
changes every adaptation draw. :func:`pinned_sum` therefore fixes the order: the array is reduced in consecutive
blocks of 8,192 elements, each block by pairwise summation (leaves of at most 128 elements with eight running sums,
halves rounded down to a multiple of eight), and the block sums are accumulated in sequence. This is the order of
NumPy 1.x to 2.2, under which the released models were trained and evaluated; every result here is independent of the
installed NumPy version.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np

BLOCK = 8192
LEAF = 128
LANES = 8
CROP = 256


def _pairwise(a: np.ndarray):
    """Pairwise sum of a 1-D array in its own dtype (the reference recursion)."""
    kind = a.dtype.type
    n = a.shape[0]
    if n < LANES:
        total = kind(0)
        for i in range(n):
            total = kind(total + a[i])
        return total
    if n <= LEAF:
        lanes = a[:LANES].copy()
        whole = n - n % LANES
        for row in a[LANES:whole].reshape(-1, LANES):
            lanes += row
        total = kind(kind(kind(lanes[0] + lanes[1]) + kind(lanes[2] + lanes[3]))
                     + kind(kind(lanes[4] + lanes[5]) + kind(lanes[6] + lanes[7])))
        for i in range(whole, n):
            total = kind(total + a[i])
        return total
    half = n // 2
    half -= half % LANES
    return kind(_pairwise(a[:half]) + _pairwise(a[half:]))


def _block_sums(blocks: np.ndarray) -> np.ndarray:
    """The pairwise sums of full blocks ``[n, BLOCK]``, vectorised over the blocks (bit-identical to :func:`_pairwise`
    per block: 64 leaves of 128 elements, combined as a balanced tree)."""
    leaves = blocks.reshape(blocks.shape[0], BLOCK // LEAF, LEAF // LANES, LANES)
    lanes = leaves[:, :, 0].copy()
    for i in range(1, LEAF // LANES):
        lanes += leaves[:, :, i]
    level = ((lanes[..., 0] + lanes[..., 1]) + (lanes[..., 2] + lanes[..., 3])) + (
        (lanes[..., 4] + lanes[..., 5]) + (lanes[..., 6] + lanes[..., 7]))
    while level.shape[1] > 1:
        level = level[:, 0::2] + level[:, 1::2]
    return level[:, 0]


def pinned_sum(values: np.ndarray):
    """Sum of all elements of a float32 or float64 array in the pinned order (module docstring), as a NumPy scalar of
    the array's dtype."""
    flat = np.ascontiguousarray(values).reshape(-1)
    if flat.dtype not in (np.float32, np.float64):
        raise TypeError(f"pinned_sum takes float32 or float64 arrays, not {flat.dtype}")
    kind = flat.dtype.type
    full = flat.shape[0] // BLOCK
    total = kind(0)
    if full:
        for value in _block_sums(flat[:full * BLOCK].reshape(full, BLOCK)):
            total = kind(total + value)
    if flat.shape[0] > full * BLOCK:
        total = kind(total + _pairwise(flat[full * BLOCK:]))
    return total


def zscore(volume: np.ndarray) -> np.ndarray:
    """Per-volume z-score in float32: ``(x - mean) / std`` with the float32 mean and (population) standard deviation
    summed in the pinned order."""
    x = np.asarray(volume, dtype=np.float32)
    flat = np.ascontiguousarray(x).reshape(-1)
    n = flat.shape[0]
    if n == 0:
        raise ValueError("an empty volume has no z-score")
    total = pinned_sum(flat)
    mean = np.float32(np.float64(total) / n)
    centred = flat - np.float32(total) / np.float32(n)
    std = np.float32(np.sqrt(np.float32(np.float64(pinned_sum(centred * centred)) / n)))
    return (x - mean) / std


def ct_statistics(volumes: Iterable[np.ndarray] | None = None, *, load: Callable[[str], np.ndarray] | None = None,
                  scans: Iterable[str] | None = None) -> tuple[float, float]:
    """Mean and standard deviation over every voxel of a fold's training CT volumes (two passes, float64, the pinned
    order), as the in-domain CT normalisation uses them. Pass the volumes, or a loader and the scan ids (each volume is
    then loaded twice instead of being held in memory)."""
    if (volumes is None) == (load is None):
        raise ValueError("pass either volumes or load and scans")
    if load is not None:
        scans = list(scans or [])
        source = lambda: (load(s) for s in scans)   # noqa: E731
    else:
        held = [np.asarray(v) for v in volumes]
        source = lambda: iter(held)   # noqa: E731
    total, count = np.float64(0.0), 0
    for volume in source():
        volume = np.asarray(volume, dtype=np.float64)
        total = total + pinned_sum(volume)
        count += volume.size
    if count == 0:
        raise ValueError("no voxels")
    mean = total / count
    spread = np.float64(0.0)
    for volume in source():
        spread = spread + pinned_sum((np.asarray(volume, dtype=np.float64) - mean) ** 2)
    return float(mean), float((spread / count) ** 0.5)


def normalize_volume(image: np.ndarray, modality: str, ct_stats: tuple[float, float] | None = None, *,
                     size: int = CROP) -> np.ndarray:
    """A prepared ``[Z, H, W]`` volume as the model reads it (float32, cropped to ``[:size, :size]``).

    ``modality`` ``"MR"``: per-volume z-score. ``"CT"``: the fold's training statistics ``ct_stats`` (``None`` gives the
    per-volume z-score, the form used for a CT volume read as a cross-domain target)."""
    if modality == "MR" or (modality == "CT" and ct_stats is None):
        out = zscore(image)
    elif modality == "CT":
        out = (np.float32(image) - float(ct_stats[0])) / float(ct_stats[1])
    else:
        raise ValueError(f"modality must be 'MR' or 'CT', not {modality!r}")
    return np.ascontiguousarray(out[:, :size, :size])
