# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""GIN-IPA appearance randomisation (Ouyang et al., "Causality-inspired single-source domain generalization for
medical image segmentation", IEEE TMI 2022), applied to the images of an episode; masks are never touched.

GIN, one draw on an image ``x`` ``[C, H, W]``: ``alpha ~ U(0, 1)``; four random convolution blocks ``C -> 2 -> 2 -> 2 ->
C``, each with a kernel size drawn from {1, 3}, weights and a shift drawn from N(0, 1), zero padding, and a LeakyReLU
(slope 0.01) after every block but the last; ``mixed = alpha y + (1 - alpha) x``, rescaled to the input's Frobenius
norm.

IPA, one draw: two GIN draws ``A`` and ``B`` and a smooth mask ``m`` in [0, 1] (an order-2 B-spline field over a grid of
N(0, 1) control points spaced at a quarter of the half-resolution image, exponentiated and min-max scaled); the view is
``A m + B (1 - m)``.

All arithmetic is float64 NumPy in a fixed order (the reductions in :func:`vimesanet.data.normalize.pinned_sum`'s
order), so a view is a pure function of the image and the generator's state; the result is float32.
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import numpy as np

from .normalize import pinned_sum

SIDES = ("support", "query")


@dataclass(frozen=True)
class GinIpaSettings:
    """GIN-IPA's settings: ``layers`` blocks of width ``width``, kernel sizes ``kernels``, LeakyReLU ``slope``, norm
    guard ``eps``; IPA's control grid (``grid`` spacings per side at ``downscale``) and B-spline ``order``; ``ipa``
    False makes a view a single GIN draw."""

    ipa: bool = True
    layers: int = 4
    width: int = 2
    kernels: tuple[int, ...] = (1, 3)
    slope: float = 0.01
    eps: float = 1e-5
    grid: int = 4
    downscale: int = 2
    order: int = 2


def _gin_draw(rng: np.random.RandomState, channels: int, settings: GinIpaSettings) -> dict:
    alpha = float(rng.random_sample())
    blocks = []
    for index in range(settings.layers):
        c_in = channels if index == 0 else settings.width
        c_out = channels if index == settings.layers - 1 else settings.width
        k = settings.kernels[rng.randint(len(settings.kernels))]
        blocks.append((rng.standard_normal((c_out, c_in, k, k)), rng.standard_normal(c_out)))
    return dict(alpha=alpha, blocks=blocks)


def _correlate(x: np.ndarray, weight: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """Zero-padded stride-1 cross-correlation of ``x`` ``[C_in, H, W]`` plus a shift, taps summed in a fixed order."""
    c_out, c_in, k, _ = weight.shape
    pad = k // 2
    height, width = x.shape[1:]
    padded = np.pad(x, ((0, 0), (pad, pad), (pad, pad))) if pad else x
    out = np.zeros((c_out, height, width))
    term = np.empty((height, width))
    for o in range(c_out):
        acc = out[o]
        for i in range(c_in):
            for dy in range(k):
                for dx in range(k):
                    np.multiply(padded[i, dy:dy + height, dx:dx + width], weight[o, i, dy, dx], out=term)
                    acc += term
        acc += shift[o]
    return out


def _gin_apply(x: np.ndarray, draw: dict, settings: GinIpaSettings) -> np.ndarray:
    y = x
    last = len(draw["blocks"]) - 1
    for index, (weight, shift) in enumerate(draw["blocks"]):
        y = _correlate(y, weight, shift)
        if index < last:
            y = np.where(y > 0.0, y, settings.slope * y)
    alpha = draw["alpha"]
    mixed = alpha * y + (1.0 - alpha) * x
    norm_in = math.sqrt(float(pinned_sum(x * x)))
    norm_mixed = math.sqrt(float(pinned_sum(mixed * mixed)))
    return mixed * (1.0 / (norm_mixed + settings.eps)) * norm_in


def _spacing(size: int, settings: GinIpaSettings) -> int:
    step, rest = divmod(int(size), settings.downscale * settings.grid)
    if rest or step < 1:
        raise ValueError(f"an image side of {size} px is not a multiple of downscale x grid "
                         f"= {settings.downscale * settings.grid}")
    return step


def _points(size: int, settings: GinIpaSettings) -> int:
    return int(math.ceil((size / settings.downscale) / _spacing(size, settings))) + 2


def _bspline(spacing: int, order: int) -> np.ndarray:
    box = np.ones(spacing, dtype=np.int64)
    kernel = box
    for i in range(1, order + 1):
        kernel = np.convolve(np.pad(kernel, i * spacing), box, mode="valid")
    return kernel / float(spacing) ** order


@functools.lru_cache(maxsize=16)
def _axis_basis(size: int, settings: GinIpaSettings) -> np.ndarray:
    """The field along one axis as a matrix of the control points: the B-spline's transposed convolution at stride s,
    the centring crop, then align-corners bilinear up-sampling to ``size``."""
    s = _spacing(size, settings)
    half = size / settings.downscale
    cells = int(math.ceil(half / s))
    inner = s * cells - (s - 1)
    diff = inner - half
    sign = 1 if diff > 0 else -1 if diff < 0 else 0
    floor = math.floor(abs(diff) / 2) * sign
    crop_start, crop_end = int(floor + (diff % 2) * sign), int(floor)
    n = cells + 2
    kernel = _bspline(s, settings.order)
    length, pad = len(kernel), (len(kernel) - 1) // 2
    out_len = (n - 1) * s - 2 * pad + length
    transposed = np.zeros((out_len, n))
    for j in range(n):
        for o in range(out_len):
            index = o - j * s + pad
            if 0 <= index < length:
                transposed[o, j] = kernel[index]
    start, stop = s + crop_start, -s - crop_end
    if stop >= 0 or not 0 <= start < out_len + stop:
        raise ValueError(f"the field's crop [{start}:{stop}] of {out_len} rows is empty at {size} px")
    rows = transposed[start:out_len + stop]
    count = rows.shape[0]
    if size / count > 1:
        if math.floor(count * (size / count)) != size:
            raise ValueError(f"up-sampling {count} rows by {size / count} does not give {size}")
        upsample = np.zeros((size, count))
        for dst in range(size):
            src = dst * (count - 1) / (size - 1)
            low = min(int(math.floor(src)), count - 1)
            high = min(low + 1, count - 1)
            frac = src - low
            upsample[dst, low] += 1.0 - frac
            upsample[dst, high] += frac
        basis = np.zeros((size, n))
        for dst in range(size):
            for src in range(count):
                if upsample[dst, src]:
                    basis[dst] += upsample[dst, src] * rows[src]
    elif count == size:
        basis = rows.copy()
    else:
        raise ValueError(f"the field holds {count} rows for {size} px")
    basis.setflags(write=False)
    return basis


def _mask_draw(rng: np.random.RandomState, height: int, width: int, settings: GinIpaSettings) -> np.ndarray:
    points = rng.standard_normal((_points(height, settings), _points(width, settings)))
    points = points / (1e-20 + float(np.max(np.abs(points))))
    return points / math.sqrt(1e-6 + float(pinned_sum(points * points)))


def _mask_apply(points: np.ndarray, height: int, width: int, settings: GinIpaSettings) -> np.ndarray:
    by, bx = _axis_basis(int(height), settings), _axis_basis(int(width), settings)
    rows = np.zeros((points.shape[0], width))
    for i in range(points.shape[0]):
        for j in range(points.shape[1]):
            rows[i] += points[i, j] * bx[:, j]
    field = np.zeros((height, width))
    for i in range(points.shape[0]):
        field += by[:, i, None] * rows[i][None, :]
    biased = np.exp(field)
    low, high = float(np.min(biased)), float(np.max(biased))
    return (biased - low + 1e-20) / (high - low + 1e-20)


def appearance_draw(rng: np.random.RandomState, shape: tuple, settings: GinIpaSettings) -> dict:
    """One image's draws for an image of ``shape`` ``[C, H, W]``: GIN A, then (IPA) GIN B and the mask's points."""
    channels, height, width = (int(v) for v in shape)
    draw = dict(a=_gin_draw(rng, channels, settings))
    if settings.ipa:
        draw["b"] = _gin_draw(rng, channels, settings)
        draw["points"] = _mask_draw(rng, height, width, settings)
    return draw


def appearance_apply(image: np.ndarray, draw: dict, settings: GinIpaSettings) -> np.ndarray:
    """The view of one image ``[C, H, W]`` under a draw (float32)."""
    x = np.asarray(image, dtype=np.float64)
    if not np.isfinite(x).all():
        raise FloatingPointError("a non-finite image")
    a = _gin_apply(x, draw["a"], settings)
    if settings.ipa:
        b = _gin_apply(x, draw["b"], settings)
        m = _mask_apply(draw["points"], x.shape[1], x.shape[2], settings)[None]
        a = a * m + b * (1.0 - m)
    out = a.astype(np.float32)
    if not np.isfinite(out).all():
        raise FloatingPointError("a non-finite view")
    return out


def episode_views(episode: dict, rng: np.random.RandomState, settings: GinIpaSettings) -> dict:
    """A copy of ``episode`` with ``support_img`` and ``query_img`` (``[C, H, W]`` float32) replaced by their views;
    both sides' values are drawn first, the support's before the query's."""
    draws = {side: appearance_draw(rng, np.asarray(episode[f"{side}_img"]).shape, settings) for side in SIDES}
    out = dict(episode)
    for side in SIDES:
        out[f"{side}_img"] = appearance_apply(episode[f"{side}_img"], draws[side], settings)
    return out


def coins(rng: np.random.RandomState, probability: float) -> list[bool]:
    """Whether each side keeps its view (support first): ``U(0, 1) < probability``."""
    return [bool(u < probability) for u in rng.random_sample(len(SIDES))]


def with_views(episode: dict, views: dict, keep: list[bool]) -> dict:
    """``views`` with every side whose coin is False given back the episode's own image."""
    out = dict(views)
    for side, kept in zip(SIDES, keep, strict=True):
        if not kept:
            out[f"{side}_img"] = episode[f"{side}_img"]
    return out
