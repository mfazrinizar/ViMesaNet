# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Self-episodes of test-time support adaptation, built from the protocol's support slices only.

The slices are the class's support slices that the protocol hands over for one support scan (one per chunk) with their
masks; the adapted slice is ``own``. An episode is a (support, query) pair of augmented slices:

- episode 1 (cross-slice): support role = the own slice, query role = a slice drawn uniformly from the slices;
- episode 2 (with a view): the same construction from the second seed, its query role first changed by a view:
  ``signal`` (the labelled tissue's intensity above the slice minimum scaled by ``k``, log-uniform on [1/2, 2], with a
  1-px Gaussian edge), ``size`` (a radial warp of the labelled region about its centroid, scale log-uniform on
  [1/2, 2], blending to identity at twice the region's radius) followed by ``signal``, or ``shift`` (with a
  probability, the slice and mask translated so that a fraction U(0.25, 1.25) of the region's extent leaves the field
  across the nearer border) followed by ``signal``; when no shift is drawn, the form's base view (``signal``, or
  ``size`` then ``signal``) is applied instead.

Each role is augmented independently (:mod:`vimesanet.data.augment`), then GIN-IPA views replace each side's image with
probability 1/2 (:mod:`vimesanet.data.gin_ipa`). The draws come from ``RandomState([seed, stream, e])`` per kind
(:data:`~vimesanet.adaptation.seeds.STREAMS`). No query image or label of the evaluation enters an episode.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter

from ..data.augment import SABS_AUG, augment_pair
from ..data.gin_ipa import GinIpaSettings, coins, episode_views, with_views
from ..data.normalize import pinned_sum
from .seeds import generator

SIGNAL_RANGE = (0.5, 2.0)
SCALE_RANGE = (0.5, 2.0)
SHIFT_RANGE = (0.25, 1.25)
SIGNAL_SIGMA = 1.0
RAISE_STEPS = 16
VIEWS = ("none", "signal", "size", "shift")

Slices = Sequence[tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class EpisodeSettings:
    """The augmentation of every role and the GIN-IPA views with their probability."""

    gin: GinIpaSettings = field(default_factory=GinIpaSettings)
    gin_probability: float = 0.5
    augmentation: dict = field(default_factory=lambda: dict(SABS_AUG), hash=False)


def episode(slices: Slices, i: int, j: int, seed: int, e: int, settings: EpisodeSettings) -> dict:
    """Episode ``e`` with the support role from slice ``i`` and the query role from slice ``j``: images and masks
    ``[1, H, W]`` float32, the GIN-IPA coins and the pair."""
    rng = generator(seed, "augment", e)
    out: dict = {}
    for role, index in (("support", i), ("query", j)):
        out[f"{role}_img"], out[f"{role}_mask"] = augment_pair(slices[index][0], slices[index][1], rng,
                                                               settings.augmentation)
    viewed = episode_views(out, generator(seed, "gin", e), settings.gin)
    keep = coins(generator(seed, "coins", e), settings.gin_probability)
    out = with_views(out, viewed, keep)
    out["coins"] = keep
    out["pair"] = [int(i), int(j)]
    return out


def query_index(seed: int, e: int, n: int) -> int:
    return int(generator(seed, "pair", e).randint(n))


def cross_episode(slices: Slices, own: int, seed: int, e: int, settings: EpisodeSettings) -> dict:
    """Episode 1: the own slice as support, a uniformly drawn slice as query."""
    return episode(slices, own, query_index(seed, e, len(slices)), seed, e, settings)


# ---------------------------------------------------------------------------------------------------------------------
# Views of the second episode's query role

def log_uniform(u: float, low: float, high: float) -> float:
    """``exp(log low + u (log high - log low))`` (``low`` itself at ``u <= 0``)."""
    low, high = float(low), float(high)
    if high == low or float(u) <= 0.0:
        return low
    return math.exp(math.log(low) + float(u) * (math.log(high) - math.log(low)))


def signal_view(image: np.ndarray, mask: np.ndarray, k: float) -> np.ndarray:
    """The labelled tissue's signal above the slice minimum multiplied by ``k`` (a 1-px Gaussian edge)."""
    x = np.asarray(image, dtype=np.float32)
    if k == 1.0:
        return x
    g = np.clip(gaussian_filter((np.asarray(mask) > 0.5).astype(np.float32), SIGNAL_SIGMA), 0.0, 1.0)
    return (x + np.float32(k - 1.0) * (x - x.min()) * g).astype(np.float32)


def _geometry(mask: np.ndarray) -> dict | None:
    rows, cols = np.nonzero(np.asarray(mask) > 0.5)
    if rows.size == 0:
        return None
    rows, cols = rows.astype(np.float64), cols.astype(np.float64)
    c_row, c_col = float(pinned_sum(rows) / rows.size), float(pinned_sum(cols) / cols.size)
    dr, dc = rows - c_row, cols - c_col
    return dict(c_row=c_row, c_col=c_col, radius=float(np.sqrt(dr * dr + dc * dc).max()), dr=dr, dc=dc)


def _scale_bounds(geometry: dict, shape: tuple, scale: tuple) -> tuple[float, float]:
    """The scale range with its top lowered so that every scaled region pixel stays inside the field."""
    h, w = (int(v) for v in shape)
    fit = math.inf
    for d, c, n in ((geometry["dr"], geometry["c_row"], h), (geometry["dc"], geometry["c_col"], w)):
        pos, neg = d > 0.0, d < 0.0
        if pos.any():
            fit = min(fit, float((((n - 1) - c) / d[pos]).min()))
        if neg.any():
            fit = min(fit, float((c / (-d[neg])).min()))
    return float(scale[0]), float(min(scale[1], fit))


def _bilinear(image: np.ndarray, rows: np.ndarray, cols: np.ndarray, fill: float) -> np.ndarray:
    img = np.asarray(image, dtype=np.float64)
    h, w = img.shape
    inside = (rows >= 0.0) & (rows <= h - 1) & (cols >= 0.0) & (cols <= w - 1)
    r = np.clip(rows, 0.0, h - 1)
    c = np.clip(cols, 0.0, w - 1)
    r0, c0 = np.floor(r).astype(np.int64), np.floor(c).astype(np.int64)
    r1, c1 = np.minimum(r0 + 1, h - 1), np.minimum(c0 + 1, w - 1)
    fr, fc = r - r0, c - c0
    value = ((1.0 - fr) * (1.0 - fc) * img[r0, c0] + (1.0 - fr) * fc * img[r0, c1] + fr * (1.0 - fc) * img[r1, c0]
             + fr * fc * img[r1, c1])
    return np.where(inside, value, float(fill))


def _radial_warp(image: np.ndarray, mask: np.ndarray, s: float, geometry: dict) -> tuple[np.ndarray, np.ndarray]:
    """The slice and mask rescaled by ``s`` about the region's centroid within its radius ``R``, linear on [R, 2R],
    identity beyond 2R."""
    x = np.asarray(image, dtype=np.float32)
    if float(s) == 1.0 or geometry["radius"] == 0.0:
        return image, mask
    if not 0.0 < float(s) < 2.0:
        raise ValueError(f"the warp needs 0 < s < 2, not {s}")
    h, w = x.shape
    rr, cc = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    dr, dc = rr - geometry["c_row"], cc - geometry["c_col"]
    d = np.sqrt(dr * dr + dc * dc)
    s, radius = float(s), float(geometry["radius"])
    rho = np.where(d <= s * radius, d / s, radius + (d - s * radius) / (2.0 - s))
    ratio = np.divide(rho, d, out=np.ones_like(d), where=d > 0.0)
    identity = d >= 2.0 * radius
    rows = np.where(identity, rr, geometry["c_row"] + dr * ratio)
    cols = np.where(identity, cc, geometry["c_col"] + dc * ratio)
    out = _bilinear(x, rows, cols, float(np.min(x))).astype(np.float32)
    fg = _bilinear((np.asarray(mask) > 0.5).astype(np.float64), rows, cols, 0.0)
    return out, (fg > 0.5).astype(np.float32)


def size_view(image: np.ndarray, mask: np.ndarray, u: float, scale: tuple = SCALE_RANGE):
    """The size warp: ``s`` log-uniform on the scale range (its top lowered so no region pixel leaves the field),
    raised towards 1 only if the warped mask would be empty. Returns ``(image, mask, s)``."""
    geometry = _geometry(mask)
    if geometry is None:
        return image, mask, 1.0
    if geometry["radius"] == 0.0:
        return image, mask, 1.0
    low, high = _scale_bounds(geometry, np.asarray(mask).shape, scale)
    s = log_uniform(u, low, high)
    x, m = _radial_warp(image, mask, s, geometry)
    if not (np.asarray(m) > 0.5).any():
        base = s
        for i in range(1, RAISE_STEPS + 1):
            s = 1.0 if i == RAISE_STEPS else base * (1.0 / base) ** (i / RAISE_STEPS)
            x, m = _radial_warp(image, mask, s, geometry)
            if (np.asarray(m) > 0.5).any():
                break
    return x, m, float(s)


def _translated(array: np.ndarray, dr: int, dc: int, fill) -> np.ndarray:
    a = np.asarray(array)
    h, w = a.shape
    out = np.full_like(a, fill)
    r_lo, r_hi = max(0, dr), min(h, h + dr)
    c_lo, c_hi = max(0, dc), min(w, w + dc)
    if r_lo < r_hi and c_lo < c_hi:
        out[r_lo:r_hi, c_lo:c_hi] = a[r_lo - dr:r_hi - dr, c_lo - dc:c_hi - dc]
    return out


def shift_view(image: np.ndarray, mask: np.ndarray, axis: int, q: float):
    """The shifted-out view: ``k = max(1, ceil(q extent))`` lines of the region's bounding box leave the field across
    the nearer border along ``axis``; the uncovered field takes the slice minimum, the mask 0. ``None`` for an empty
    mask."""
    fg = np.asarray(mask) > 0.5
    if not fg.any():
        return None
    h, w = fg.shape
    rows, cols = np.flatnonzero(fg.any(axis=1)), np.flatnonzero(fg.any(axis=0))
    r0, r1, c0, c1 = int(rows[0]), int(rows[-1]), int(cols[0]), int(cols[-1])
    if int(axis) == 0:
        k = max(1, int(math.ceil(float(q) * (r1 - r0 + 1))))
        dr, dc = (-k - r0, 0) if r0 <= h - 1 - r1 else ((h - 1 + k) - r1, 0)
    else:
        k = max(1, int(math.ceil(float(q) * (c1 - c0 + 1))))
        dr, dc = (0, -k - c0) if c0 <= w - 1 - c1 else (0, (w - 1 + k) - c1)
    x = np.asarray(image, dtype=np.float32)
    level = np.float32(float(np.min(np.asarray(image))))
    return (_translated(x, dr, dc, level),
            _translated((np.asarray(mask) > 0.5).astype(np.float32), dr, dc, np.float32(0.0)))


@dataclass(frozen=True)
class View:
    """The second episode's view: ``kind`` ``"signal"``, ``"size"`` (size then signal) or ``"shift"`` (with
    probability ``shift``, a shifted-out view then signal; otherwise the ``base`` view, ``"signal"`` or ``"size"``)."""

    kind: str
    shift: float = 0.0
    base: str = "signal"

    def __post_init__(self) -> None:
        if self.kind not in ("signal", "size", "shift") or self.base not in ("signal", "size"):
            raise ValueError(f"unknown view {self}")
        if not 0.0 <= float(self.shift) <= 1.0:
            raise ValueError("the shift probability must lie in [0, 1]")


def _base_view(kind: str, image: np.ndarray, mask: np.ndarray, u_s: float, u_k: float):
    if kind == "size":
        image, mask, _ = size_view(image, mask, u_s)
    return signal_view(image, mask, log_uniform(u_k, *SIGNAL_RANGE)), mask


def viewed(view: View, image: np.ndarray, mask: np.ndarray, seed2: int, e: int):
    """The second episode's query role after its view (module docstring)."""
    u_s = float(generator(seed2, "scale", e).random_sample())
    u_k = float(generator(seed2, "signal", e).random_sample())
    if view.kind != "shift":
        return _base_view(view.kind, image, mask, u_s, u_k)
    rng = generator(seed2, "shift", e)
    u = float(rng.random_sample())
    rng.uniform(0.3, 0.9)                      # an unused draw, kept so that the axis and q draws stay in place
    axis = int(rng.randint(2))
    q = float(rng.uniform(*SHIFT_RANGE))
    shifted = shift_view(image, mask, axis, q) if u < view.shift else None
    if shifted is None:
        return _base_view(view.base, image, mask, u_s, u_k)
    return signal_view(shifted[0], shifted[1], log_uniform(u_k, *SIGNAL_RANGE)), shifted[1]


def second_episode(slices: Slices, own: int, view: View, seed2: int, e: int, settings: EpisodeSettings) -> dict:
    """Episode 2: the own slice as support, a uniformly drawn slice (from ``seed2``) with its view as query."""
    j = query_index(seed2, e, len(slices))
    image, mask = viewed(view, slices[j][0], slices[j][1], seed2, e)
    out = episode([slices[own], (image, mask)], 0, 1, seed2, e, settings)
    out["pair"] = [int(own), j]
    return out
