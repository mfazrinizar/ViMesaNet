# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""A synthetic prepared CHAOST2-like dataset for the training tests: 20 small scans, box supervoxels in two z-bands,
organ labels on the middle slices, and a tiny ViMesaNet-IC configuration."""
from __future__ import annotations

import gzip
import json
import struct
from pathlib import Path

import numpy as np

from vimesanet.data import CHAOST2
from vimesanet.data.supervoxels import save_supervoxels
from vimesanet.data.volumes import build_classmap

SCANS = [str(i) for i in range(1, 21)]
DEPTH, SIZE = 10, 64
TINY = dict(backbone=dict(channels=(8, 16, 24, 32), depths=(1, 2, 3, 2), heads=2, head_dim=4, value_dims=(4, 8, 8),
                          stride1_channels=8),
            train_size=64, decoder_dim=16, head_widths=(8, 8), read_value_dim=8, label_dim=4)


def write_nifti(path: Path, volume: np.ndarray, spacing=(1.25, 1.25, 7.7)) -> None:
    """A single-file NIfTI-1 volume (``[Z, Y, X]`` -> dim (X, Y, Z)), float64 or uint8, no scaling."""
    volume = np.ascontiguousarray(volume)
    codes = {np.dtype(np.float64): (64, 64), np.dtype(np.uint8): (2, 8), np.dtype(np.int32): (8, 32)}
    datatype, bitpix = codes[volume.dtype]
    header = bytearray(348)
    struct.pack_into("<i", header, 0, 348)
    struct.pack_into("<8h", header, 40, 3, volume.shape[2], volume.shape[1], volume.shape[0], 1, 1, 1, 1)
    struct.pack_into("<hh", header, 70, datatype, bitpix)
    struct.pack_into("<8f", header, 76, 1.0, *spacing, 1.0, 1.0, 1.0, 1.0)
    struct.pack_into("<f", header, 108, 352.0)
    struct.pack_into("<ff", header, 112, 1.0, 0.0)
    header[344:348] = b"n+1\x00"
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb") as handle:
        handle.write(bytes(header) + b"\x00" * 4 + volume.tobytes())


def box_supervoxels(depth: int = DEPTH, size: int = SIZE) -> np.ndarray:
    """15 x 15 boxes on a background grid: ids 1-16 on slices 0-4 and 17-32 on slices 5-9 (two z-bands, so absent
    slices exist)."""
    volume = np.zeros((depth, size, size), dtype=np.int32)
    for z in range(depth):
        band = 0 if z < depth // 2 else 16
        for i in range(4):
            for j in range(4):
                volume[z, 16 * i:16 * i + 15, 16 * j:16 * j + 15] = band + 4 * i + j + 1
    return volume


def make_dataset(root: Path) -> Path:
    """The prepared folder (images, labels, classmap) under ``root``; returns ``root``."""
    folder = root / CHAOST2.folder
    labels = {}
    for index, scan in enumerate(SCANS):
        rng = np.random.RandomState(index)
        yy, xx = np.mgrid[:SIZE, :SIZE]
        image = np.stack([200.0 * np.exp(-((yy - 30 - z) ** 2 + (xx - 34) ** 2) / 600.0) + 20 * rng.rand(SIZE, SIZE)
                          for z in range(DEPTH)])
        label = np.zeros((DEPTH, SIZE, SIZE), dtype=np.uint8)
        label[2:8, 10:30, 10:30] = 1
        label[4:6, 40:50, 10:20] = 2
        label[4:6, 40:50, 44:54] = 3
        label[3:6, 12:22, 40:50] = 4
        write_nifti(folder / f"image_{scan}.nii.gz", image)
        write_nifti(folder / f"label_{scan}.nii.gz", label)
        labels[scan] = label
    (folder / "classmap_1.json").write_text(json.dumps(build_classmap(labels, CHAOST2)))
    return root


def make_supervoxels(path: Path, excluded: dict | None = None) -> Path:
    volumes = {}
    for scan in SCANS:
        volume = box_supervoxels()
        for z in (excluded or {}).get(scan, ()):
            volume[z] = 0
        volumes[scan] = volume
    save_supervoxels(path, volumes)
    return path
