# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Reading prepared volumes.

A prepared dataset is a folder of NIfTI volumes ``image_<id>.nii.gz`` and ``label_<id>.nii.gz`` (axial slices, ``[Z, H,
W]`` once read) and the class-slice index ``classmap_1.json`` (label name -> scan id -> the slices holding the class),
as :mod:`vimesanet.data.prepare` writes it. NIfTI files are read with SimpleITK or, without it, nibabel
(``pip install vimesanet[data]``), or else by the built-in NIfTI-1 reader.
"""
from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .datasets import DatasetSpec, dataset
from .normalize import CROP, ct_statistics, normalize_volume

CLASSMAP = "classmap_1.json"


def read_volume(path: str | os.PathLike) -> np.ndarray:
    """A NIfTI volume as a ``[Z, Y, X]`` array (SimpleITK's array order). Without SimpleITK and nibabel, single-file
    NIfTI-1 volumes without intensity scaling (the prepared volumes) are read directly."""
    try:
        import SimpleITK as sitk
    except ImportError:
        try:
            import nibabel
        except ImportError:
            from .supervoxels import read_nifti
            return read_nifti(path)[0]
        return np.asanyarray(nibabel.load(str(path)).dataobj).transpose(2, 1, 0)
    return sitk.GetArrayFromImage(sitk.ReadImage(str(path)))


@dataclass
class FoldVolumes:
    """The scans of a fold as the model reads them.

    Attributes:
        images: scan -> ``[Z, size, size]`` float32, normalised and cropped.
        labels: scan -> ``[Z, size, size]`` uint8, cropped like the images (the support masks and the predicted plane).
        stored: scan -> ``[Z, H, W]`` uint8, the stored label planes (SABS: 257 x 257), on which organ pixels are
            counted.
        ct_stats: the CT normalisation statistics used (``None`` for a per-volume z-score).
    """

    images: dict[str, np.ndarray]
    labels: dict[str, np.ndarray]
    stored: dict[str, np.ndarray]
    ct_stats: tuple[float, float] | None


class PreparedDataset:
    """A prepared dataset (module docstring).

    Args:
        root: the prepared root (holding ``spec.folder``) or the dataset folder itself.
        spec: the dataset (a :class:`~vimesanet.data.datasets.DatasetSpec` or its name).
    """

    def __init__(self, root: str | os.PathLike, spec: DatasetSpec | str) -> None:
        self.spec = dataset(spec) if isinstance(spec, str) else spec
        root = Path(root)
        self.folder = root / self.spec.folder if (root / self.spec.folder).is_dir() else root
        if not self.folder.is_dir():
            raise FileNotFoundError(f"{self.folder} is not a folder")
        self._labels: dict[str, np.ndarray] = {}

    def scan_ids(self) -> list[str]:
        """The prepared scans' ids, sorted as integers."""
        ids = [p.name[len("image_"):-len(".nii.gz")] for p in self.folder.glob("image_*.nii.gz")]
        return sorted(ids, key=int)

    def path(self, kind: str, scan: str) -> Path:
        return self.folder / f"{kind}_{scan}.nii.gz"

    def image(self, scan: str) -> np.ndarray:
        """The stored image volume ``[Z, H, W]`` (before normalisation)."""
        return read_volume(self.path("image", scan))

    def label(self, scan: str) -> np.ndarray:
        """The stored label volume ``[Z, H, W]`` as uint8 (cached)."""
        scan = str(scan)
        if scan not in self._labels:
            label = read_volume(self.path("label", scan))
            if label.ndim != 3 or not np.array_equal(label, np.rint(label)) or label.min() < 0 or label.max() > 255:
                raise ValueError(f"{self.path('label', scan)}: not a [Z, H, W] volume of small non-negative integers")
            self._labels[scan] = np.ascontiguousarray(label.astype(np.uint8))
        return self._labels[scan]

    def classmap(self) -> dict[str, dict[str, list[int]]]:
        """``classmap_1.json``: label name -> scan id -> the slices holding the class."""
        return json.loads((self.folder / CLASSMAP).read_text())

    def ct_statistics(self, scans: Iterable[str]) -> tuple[float, float]:
        """The CT normalisation statistics of the given (training) scans."""
        return ct_statistics(load=self.image, scans=[str(s) for s in scans])

    def volumes(self, scans: Iterable[str], *, ct_stats: tuple[float, float] | None = None,
                size: int = CROP) -> FoldVolumes:
        """The scans as the model reads them (``ct_stats`` for in-domain CT; ``None`` gives the per-volume
        z-score)."""
        images, labels, stored = {}, {}, {}
        for scan in dict.fromkeys(str(s) for s in scans):
            image = normalize_volume(self.image(scan), self.spec.modality, ct_stats, size=size)
            label = self.label(scan)
            if label.shape[0] != image.shape[0] or label.shape[1] < size or label.shape[2] < size:
                raise ValueError(f"scan {scan}: image {image.shape} and stored label {label.shape} do not match")
            images[scan] = image
            labels[scan] = np.ascontiguousarray(label[:, :size, :size])
            stored[scan] = label
        return FoldVolumes(images=images, labels=labels, stored=stored,
                           ct_stats=None if ct_stats is None else (float(ct_stats[0]), float(ct_stats[1])))


def build_classmap(labels: Mapping[str, np.ndarray], spec: DatasetSpec) -> dict[str, dict[str, list[int]]]:
    """The class-slice index ``classmap_1.json`` of stored label volumes: label name -> scan id -> the slices holding
    at least one pixel of the class (for CHAOST2 the reference lists slices whose label sum is at least 1, which with
    one pixel is the same set for every foreground class)."""
    classmap: dict[str, dict[str, list[int]]] = {name: {} for name in spec.label_names}
    for scan, volume in labels.items():
        volume = np.asarray(volume)
        slice_sum = volume.sum(axis=(1, 2))
        for cls, name in enumerate(spec.label_names):
            hits = volume == cls
            enough = hits.sum(axis=(1, 2)) >= 1 if spec.classmap_rule == "sabs" else slice_sum >= 1
            classmap[name][str(scan)] = np.flatnonzero(hits.any(axis=(1, 2)) & enough).tolist()
    return classmap
