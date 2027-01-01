# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Per-slice decision rules over the model's logits.

``t0``  the prediction is ``logits > 0``.

``ges`` a per-slice threshold chosen from the slice's own logits ``L`` and intensities ``x`` (no label, no other slice):
        for each candidate ``t`` in {-3, ..., 5} with a non-empty ``P_t = L > t``,

        - ``step_t``: the mean of ``L`` on ``P_t``'s 2-px inner band minus its mean on the 2-px outer band (0 when the
          outer band is empty), rounded to 5 decimals;
        - ``edge_t``: the mean of the edge map ``g = |Sobel(G_1 * x)|`` on ``P_t``'s inner boundary, rounded to 6
          decimals;

        and ``t* = argmax log(step_t) + 1.5 log(edge_t) + 0.05 t`` over the candidates with ``step_t > 0`` and
        ``edge_t > 0`` (ties to the lowest ``t``). Without such a candidate ``t*`` is the ``eet`` threshold.

``eet`` ``t* = argmax (step_t x edge_t)`` (unrounded terms; an empty ``P_t`` scores -1e9) over ``t`` in {-2, ..., 4}
        (ties to the lowest ``t``).

Bands: inner boundary ``P & ~erode(P)``, inner band ``P & ~erode(P, 2)``, outer band ``dilate(P, 2) & ~P`` (cross
structuring element, zero border). The rules read the logits as stored in half precision: float32 logits are rounded
to float16 (clipped to the float16 range) and a value whose sign disagrees with the float32 decision ``L > 0`` is set
to the smallest float16 of the right sign (:func:`stored_logits`), so ``t0`` is the same on both.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage as ndi

from ..data.normalize import pinned_sum

F16_MAX = 65504.0
F16_TINY = np.float16(2.0 ** -24)
GES_TAUS = (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0)
EET_TAUS = (-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0)
GES_EDGE_WEIGHT = 1.5
GES_THRESHOLD_WEIGHT = 0.05
EMPTY_SCORE = -1e9
RULES = ("t0", "eet", "ges")


def to_float16(logits: np.ndarray) -> tuple[np.ndarray, int]:
    """Float32 logits rounded to float16 (clipped to the finite range); ``(array, values clipped)``."""
    x = np.asarray(logits, dtype=np.float32)
    clipped = int(np.count_nonzero(np.abs(x) > F16_MAX))
    return np.clip(x, -F16_MAX, F16_MAX).astype(np.float16), clipped


def repair(logits16: np.ndarray, bits: np.ndarray) -> tuple[np.ndarray, int]:
    """Float16 logits whose sign disagrees with the decision bits set to the smallest float16 of the right sign;
    ``(array, values repaired)``."""
    l16 = np.asarray(logits16, dtype=np.float16)
    bits = np.asarray(bits, dtype=bool)
    wrong = (l16 > 0) != bits
    count = int(np.count_nonzero(wrong))
    if not count:
        return l16, 0
    out = l16.copy()
    out[wrong & bits] = F16_TINY
    out[wrong & ~bits] = -F16_TINY
    return out, count


def stored_logits(logits: np.ndarray) -> np.ndarray:
    """The half-precision logits the rules read, as float32 (module docstring)."""
    logits = np.asarray(logits, dtype=np.float32)
    return repair(to_float16(logits)[0], logits > 0)[0].astype(np.float32)


def edge_map(image: np.ndarray) -> np.ndarray:
    """``|Sobel(G_1 * x)|`` of one slice (float64)."""
    smooth = ndi.gaussian_filter(np.asarray(image, dtype=np.float64), 1.0)
    return np.hypot(ndi.sobel(smooth, 0), ndi.sobel(smooth, 1))


def _mean(values: np.ndarray) -> float:
    """The mean in the array's dtype, summed in the pinned order."""
    return float(values.dtype.type(np.float64(pinned_sum(values)) / values.size))


def _bands(p: np.ndarray):
    inner = p & ~ndi.binary_erosion(p)
    band_in = p & ~ndi.binary_erosion(p, iterations=2)
    band_out = ndi.binary_dilation(p, iterations=2) & ~p
    return inner, band_in, band_out


def terms(logits: np.ndarray, edges: np.ndarray, t: float) -> tuple[float, float] | None:
    """``(step_t, edge_t)`` of the candidate ``logits > t`` (unrounded), ``None`` when it is empty."""
    p = logits > t
    if not p.any():
        return None
    inner, band_in, band_out = _bands(p)
    edge = _mean(edges[inner])
    inside = _mean(logits[band_in])
    outside = _mean(logits[band_out]) if band_out.any() else 0.0
    return inside - outside, edge


def eet_threshold(logits: np.ndarray, image: np.ndarray, taus=EET_TAUS) -> float:
    """The ``eet`` threshold of one slice (module docstring)."""
    logits = np.asarray(logits, dtype=np.float32)
    taus = tuple(float(t) for t in taus)
    if len(taus) == 1:
        return taus[0]
    edges = edge_map(image)
    scores = []
    for t in taus:
        found = terms(logits, edges, t)
        scores.append(EMPTY_SCORE if found is None else found[0] * found[1])
    return taus[max(range(len(taus)), key=lambda i: scores[i])]


def ges_threshold(logits: np.ndarray, image: np.ndarray) -> tuple[float, bool]:
    """The ``ges`` threshold of one slice and whether it fell back to ``eet`` (module docstring)."""
    logits = np.asarray(logits, dtype=np.float32)
    edges = edge_map(image)
    best, chosen = None, None
    for t in GES_TAUS:
        found = terms(logits, edges, t)
        if found is None:
            continue
        step, edge = round(found[0], 5), round(found[1], 6)
        if step <= 0 or edge <= 0:
            continue
        score = math.log(step) + GES_EDGE_WEIGHT * math.log(edge) + GES_THRESHOLD_WEIGHT * t
        if best is None or score > best:
            best, chosen = score, t
    if chosen is None:
        return eet_threshold(logits, image), True
    return float(chosen), False


def threshold(rule: str, logits: np.ndarray, image: np.ndarray) -> float:
    """The threshold of a rule on one slice's float32 logits (``eet`` and ``ges`` read :func:`stored_logits`)."""
    if rule == "t0":
        return 0.0
    stored = stored_logits(logits)
    if rule == "eet":
        return eet_threshold(stored, image)
    if rule == "ges":
        return ges_threshold(stored, image)[0]
    raise ValueError(f"rule must be one of {RULES}, not {rule!r}")


def decide(rule: str, logits: np.ndarray, image: np.ndarray) -> tuple[np.ndarray, float]:
    """``(prediction [H, W] bool, threshold)`` of one slice under a rule."""
    t = threshold(rule, logits, image)
    if rule == "t0":
        return np.asarray(logits, dtype=np.float32) > 0, t
    return stored_logits(logits) > t, t
