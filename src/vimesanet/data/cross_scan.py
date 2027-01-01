# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Cross-scan supervoxel pairs: label-free correspondences between supervoxels of two training scans, which give
training episodes whose support and query come from different patients.

The rule (:func:`cross_scan_pairs`), over the training scans of a fold, built from the images as the model reads them
and from their supervoxels:

1. each scan in a common frame: the body (MR: the voxels above the volume's 60th percentile; CT: above the volume's
   minimum), its in-plane bounding box sampled at 64 x 64 nearest pixels, the volume at 32 nearest slices along z, the
   image standardised;
2. for each pair of scans ``A < B`` (numeric ids) the z map ``t = a (c - 1/2) + 1/2 + b`` from a fixed grid of
   scales ``a`` and shifts ``b`` (:data:`GRIDS`) with the highest normalised cross-correlation of the two frames over
   the planes of A that land inside B (at least 16; the first maximum in grid order);
3. the overlap (IoU) of every supervoxel of A with every supervoxel of B in the aligned frame; a pair is kept when the
   two are each other's best partner, the IoU is at least 0.3 and both are drawable by the episode sampler.

Setting 2: with ``admissible`` given, nothing of an excluded slice is read. The body, its box and the standardisation
use the admissible slices only; the frame's planes keep their heights and a plane on an excluded slice is empty; a z
map is admitted when, besides step 2's condition, the jointly non-empty planes number at least
``max(4, ceil(non-empty planes of A / 2))``, and the correlation and the overlap use those planes only. With every
slice admissible this is the rule above.

Every float reduction is summed in the pinned order of :func:`vimesanet.data.normalize.pinned_sum`, so the pairs do
not depend on the installed NumPy version.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping

import numpy as np

from .normalize import pinned_sum

PLANES, POINTS = 32, 64
MIN_IOU = 0.3
MIN_PLANES = PLANES // 2
MIN_JOINT = 4
GRIDS = {
    "MR": dict(scales=(0.8, 0.9, 1.0, 1.1, 1.25), shifts=tuple(float(v) for v in np.linspace(-0.25, 0.25, 11))),
    "CT": dict(scales=(0.5, 0.625, 0.8, 1.0, 1.25, 1.6, 2.0),
               shifts=tuple(float(v) for v in np.linspace(-0.5, 0.5, 21))),
}


def _mean(values: np.ndarray) -> np.float64:
    return pinned_sum(values) / values.size


def _standardised(values: np.ndarray) -> np.ndarray:
    mean = _mean(values)
    spread = np.sqrt(pinned_sum((values - mean) * (values - mean)) / values.size)
    return (values - mean) / (spread + 1e-6)


def body_of(image: np.ndarray, modality: str) -> np.ndarray:
    """The body's voxels (rule, step 1)."""
    if modality == "MR":
        return image > np.percentile(image, 60)
    if modality == "CT":
        return image > image.min()
    raise ValueError(f"modality must be 'MR' or 'CT', not {modality!r}")


def frame_of(image: np.ndarray, supervoxels: np.ndarray, modality: str,
             admissible: Iterable[int] | None = None) -> dict:
    """One scan in the common frame: ``im`` ``[32, 64, 64]`` standardised (0 on empty planes), ``sv`` the supervoxel
    ids, ``ok`` the non-empty planes, ``depth``, ``box`` and ``slices`` (the admissible slices)."""
    image, supervoxels = np.asarray(image), np.asarray(supervoxels)
    if image.ndim != 3 or supervoxels.shape != image.shape:
        raise ValueError(f"image {image.shape} and supervoxels {supervoxels.shape}: two [Z, Y, X] volumes of one shape")
    depth = int(image.shape[0])
    slices = np.arange(depth, dtype=np.int64) if admissible is None else \
        np.array(sorted({int(z) for z in admissible}), dtype=np.int64)
    if slices.size == 0 or slices[0] < 0 or slices[-1] >= depth:
        raise ValueError(f"admissible slices {slices.tolist()} of a scan of {depth} slices")
    held = image if admissible is None else image[slices]
    ys, xs = np.nonzero(body_of(held, modality).any(0))
    if ys.size == 0:
        raise ValueError("a scan without a body voxel")
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    zi = np.clip(np.round((np.arange(PLANES) + 0.5) / PLANES * depth - 0.5).astype(int), 0, depth - 1)
    ok = np.isin(zi, slices)
    yi = np.clip(np.round(y0 + (np.arange(POINTS) + 0.5) / POINTS * (y1 - y0) - 0.5).astype(int), 0, image.shape[1] - 1)
    xi = np.clip(np.round(x0 + (np.arange(POINTS) + 0.5) / POINTS * (x1 - x0) - 0.5).astype(int), 0, image.shape[2] - 1)
    im = np.zeros((PLANES, POINTS, POINTS), dtype=np.float64)
    sv = np.zeros((PLANES, POINTS, POINTS), dtype=np.int64)
    if ok.any():
        planes = zi[ok]
        im[ok] = _standardised(image[planes][:, yi][:, :, xi].astype(np.float64))
        sv[ok] = supervoxels[planes][:, yi][:, :, xi]
    return dict(im=im, sv=sv, ok=ok, depth=depth, box=(y0, y1, x0, x1), slices=slices)


def z_map(scale: float, shift: float) -> np.ndarray:
    """For each of A's planes the plane of B it lands on; -1 outside B."""
    centre = (np.arange(PLANES) + 0.5) / PLANES
    t = scale * (centre - 0.5) + 0.5 + shift
    j = np.floor(t * PLANES).astype(int)
    j[(t < 0) | (t >= 1)] = -1
    return j


def _joint(a: Mapping, b: Mapping, j: np.ndarray) -> np.ndarray:
    use = (j >= 0) & a["ok"]
    use[use] = b["ok"][j[use]]
    return use


def align(a: Mapping, b: Mapping, modality: str) -> tuple | None:
    """``(correlation, scale, shift, plane map, joint planes)`` of the best admitted z map of frame ``a`` onto ``b``;
    ``None`` when the grid admits none."""
    grid, best = GRIDS[modality], None
    least = max(MIN_JOINT, int(math.ceil(int(a["ok"].sum()) / 2)))
    for scale in grid["scales"]:
        for shift in grid["shifts"]:
            j = z_map(scale, shift)
            if (j >= 0).sum() < MIN_PLANES:
                continue
            use = _joint(a, b, j)
            if int(use.sum()) < least:
                continue
            x, y = a["im"][use], b["im"][j[use]]
            x = x - _mean(x)
            y = y - _mean(y)
            r = float(pinned_sum(x * y) / (np.sqrt(pinned_sum(x * x) * pinned_sum(y * y)) + 1e-9))
            if best is None or r > best[0]:
                best = (r, float(scale), float(shift), j, use)
    return best


def mapped_height(z: int, depth_from: int, depth_to: int, scale: float, shift: float, forward: bool) -> float:
    """The fractional slice of the other scan at the height of slice ``z``: ``forward`` maps a slice of A to B with
    the pair's z map, otherwise a slice of B back to A. Slice centres sit at ``(z + 1/2) / depth``."""
    centre = (z + 0.5) / depth_from
    other = scale * (centre - 0.5) + 0.5 + shift if forward else (centre - 0.5 - shift) / scale + 0.5
    return other * depth_to - 0.5


def cross_scan_pairs(images: Mapping[str, np.ndarray], supervoxels: Mapping[str, np.ndarray], modality: str,
                     drawable: Mapping[str, Iterable[int]], *, admissible: Mapping[str, Iterable[int]] | None = None,
                     min_iou: float = MIN_IOU) -> list[dict]:
    """The kept pairs over every pair of the given scans (module docstring), in the builder's order: dicts with the
    scans ``a < b``, their supervoxels ``s`` and ``t``, the IoU and the z map's ``scale`` and ``shift`` (the shift
    rounded to 6 decimals, as the episodes use it). ``drawable[scan]`` are the supervoxel ids the sampler can draw."""
    ids = sorted((str(s) for s in images), key=int)
    drawable = {scan: {int(v) for v in drawable[scan]} for scan in ids}
    frames = {scan: frame_of(images[scan], supervoxels[scan], modality,
                             None if admissible is None else admissible[scan]) for scan in ids}
    pairs = []
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            found = align(frames[a], frames[b], modality)
            if found is None:
                continue
            _, scale, shift, j, use = found
            sa, sb = frames[a]["sv"][use].ravel(), frames[b]["sv"][j[use]].ravel()
            na, nb = int(frames[a]["sv"].max()) + 1, int(frames[b]["sv"].max()) + 1
            joint = np.bincount(sa * nb + sb, minlength=na * nb).reshape(na, nb).astype(np.float64)
            iou = joint / np.maximum(joint.sum(1)[:, None] + joint.sum(0)[None, :] - joint, 1)
            iou[0, :] = 0
            iou[:, 0] = 0
            best_a, best_b = iou.argmax(1), iou.argmax(0)
            for s in range(1, na):
                t = int(best_a[s])
                if t == 0 or int(best_b[t]) != s or iou[s, t] < min_iou:
                    continue
                if s not in drawable[a] or t not in drawable[b]:
                    continue
                pairs.append(dict(a=a, b=b, s=int(s), t=t, iou=round(float(iou[s, t]), 6), scale=scale,
                                  shift=round(shift, 6)))
    return pairs
