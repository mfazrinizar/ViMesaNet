# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# Modified from SSL-ALPNet (https://github.com/cheng-01037/Self-supervised-Fewshot-Medical-Image-Segmentation)
# Copyright (c) 2020 Cheng. Licensed under the MIT License.
# ------------------------------------------------------------------------
"""The slice augmentation of training and support adaptation (SSL-ALPNet's ``sabs_aug``).

One draw transforms an image slice and its binary mask together:

1. affine: rotation U(-5, 5) degrees and isotropic zoom U(0.9, 1.2) about the slice centre, translation U(-5, 5) px
   per axis, shear U(-5, 5) degrees; composed as zoom @ shear @ translation @ rotation, rounded to float32, applied with
   bilinear interpolation and a zero border;
2. elastic: two U(-1, 1) displacement fields blurred by a 21 x 21 Gaussian (sigma 5) and scaled by 10, applied with
   linear interpolation and reflected borders;
3. gamma: ``x -> r ((x - min + 1e-5) / r) ** gamma + min``, ``r = max - min + 1e-5``, gamma U(0.5, 1.5).

The mask is transformed as a one-hot pair [background, foreground] with the image's interpolation, rounded, and taken
back by argmax (ties to background). Every value is drawn from one ``numpy.random.RandomState`` in a fixed order
(:func:`draw_augmentation`), so an augmentation is a pure function of the slice, the mask and the generator's state.

The affine warp and the Gaussian kernel follow OpenCV's ``warpAffine`` (bilinear, fixed-point source coordinates of
1/1024 px truncated to 1/32 px, a 32 x 32 weight table) and ``getGaussianKernel``, so the transforms equal the reference
implementation without depending on OpenCV.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

SABS_AUG = {
    "flip": {"v": False, "h": False, "t": False, "p": 0.25},
    "affine": {"rotate": 5, "shift": (5, 5), "shear": 5, "scale": (0.9, 1.2)},
    "elastic": {"alpha": 10, "sigma": 5},
    "gamma_range": (0.5, 1.5),
}

_INTER_BITS = 5
_INTER_TAB_SIZE = 1 << _INTER_BITS
_AB_BITS = max(10, _INTER_BITS)
_AB_SCALE = 1 << _AB_BITS


# ---------------------------------------------------------------------------------------------------------------------
# OpenCV-equivalent primitives

def rotation_matrix_2d(center: Sequence[float], angle: float, scale: float) -> np.ndarray:
    """OpenCV's ``getRotationMatrix2D(center, angle, scale)``: center ``(x, y)`` rounded to float32, angle in
    degrees."""
    cx, cy = (float(np.float32(c)) for c in center)
    radians = float(angle) * (math.pi / 180)
    alpha = math.cos(radians) * float(scale)
    beta = math.sin(radians) * float(scale)
    return np.array([[alpha, beta, (1 - alpha) * cx - beta * cy],
                     [-beta, alpha, beta * cx + (1 - alpha) * cy]], dtype=np.float64)


def warp_affine_bilinear(image: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """OpenCV's ``warpAffine`` with bilinear interpolation and a constant zero border, for a float32 or float64
    ``[H, W]`` or ``[H, W, C]`` image and a forward 2 x 3 map."""
    src = np.asarray(image)
    if src.dtype not in (np.float32, np.float64) or src.ndim not in (2, 3):
        raise ValueError(f"expected a float32 or float64 [H, W] or [H, W, C] image, not {src.dtype} {src.shape}")
    m = [float(v) for v in np.asarray(matrix, dtype=np.float64).reshape(-1)]
    if len(m) != 6:
        raise ValueError("matrix must be 2 x 3")
    h, w = src.shape[:2]
    planes = src.reshape(h, w, -1)
    det = m[0] * m[4] - m[1] * m[3]
    det = 1.0 / det if det != 0 else 0.0
    i0, i1, i3, i4 = m[4] * det, m[1] * -det, m[3] * -det, m[0] * det
    i2 = -i0 * m[2] - i1 * m[5]
    i5 = -i3 * m[2] - i4 * m[5]
    cols = np.arange(w, dtype=np.float64)
    rows = np.arange(h, dtype=np.float64)
    round_delta = _AB_SCALE // _INTER_TAB_SIZE // 2
    adelta = np.rint(i0 * cols * _AB_SCALE).astype(np.int64)
    bdelta = np.rint(i3 * cols * _AB_SCALE).astype(np.int64)
    x0 = np.rint((i1 * rows + i2) * _AB_SCALE).astype(np.int64) + round_delta
    y0 = np.rint((i4 * rows + i5) * _AB_SCALE).astype(np.int64) + round_delta
    xq = (x0[:, None] + adelta[None, :]) >> (_AB_BITS - _INTER_BITS)
    yq = (y0[:, None] + bdelta[None, :]) >> (_AB_BITS - _INTER_BITS)
    sx = np.clip(xq >> _INTER_BITS, -32768, 32767)
    sy = np.clip(yq >> _INTER_BITS, -32768, 32767)
    step = np.float32(1.0 / _INTER_TAB_SIZE)
    fx = (xq & (_INTER_TAB_SIZE - 1)).astype(np.float32) * step
    fy = (yq & (_INTER_TAB_SIZE - 1)).astype(np.float32) * step
    one = np.float32(1)
    weights = ((one - fy) * (one - fx), (one - fy) * fx, fy * (one - fx), fy * fx)
    padded = np.zeros((h + 2, w + 2, planes.shape[2]), dtype=src.dtype)
    padded[1:-1, 1:-1] = planes
    flat = padded.reshape(-1, planes.shape[2])
    out = None
    for (dy, dx), weight in zip(((0, 0), (0, 1), (1, 0), (1, 1)), weights, strict=True):
        index = (np.clip(sy + dy, -1, h) + 1) * (w + 2) + np.clip(sx + dx, -1, w) + 1
        term = flat[index] * weight.astype(src.dtype)[..., None]
        out = term if out is None else out + term
    return out.reshape(src.shape)


def gaussian_kernel(ksize: int, sigma: float) -> np.ndarray:
    """OpenCV's ``getGaussianKernel(ksize, sigma, CV_64F)`` for an odd ``ksize`` (its bit-exact layout)."""
    if ksize < 1 or ksize % 2 == 0 or not sigma > 0:
        raise ValueError("ksize must be odd and positive and sigma positive")
    scale2x = -0.125 / (float(sigma) * float(sigma))
    values = [math.exp(float(x * x) * scale2x) for x in range(1 - ksize, 0, 2)]
    total = 0.0
    for value in values:
        total += value
    mul = 1.0 / (total * 2 + 1.0)
    half = [value * mul for value in values]
    return np.array(half + [mul] + half[::-1], dtype=np.float64)


def gaussian_blur(field: np.ndarray, ksize: int, sigma: float) -> np.ndarray:
    """OpenCV's ``GaussianBlur`` of a 2-D float64 field: separable, rows then columns, reflect-101 borders."""
    data = np.asarray(field)
    if data.dtype != np.float64 or data.ndim != 2:
        raise TypeError("gaussian_blur takes a 2-D float64 field")
    kernel = gaussian_kernel(ksize, sigma)
    if data.shape[1] > 1:
        data = ndimage.correlate1d(data, kernel, axis=1, mode="mirror")
    if data.shape[0] > 1:
        data = ndimage.correlate1d(data, kernel, axis=0, mode="mirror")
    return data


# ---------------------------------------------------------------------------------------------------------------------
# The transforms

def _rotation(rotation: float, shape: Sequence[int]) -> np.ndarray:
    return np.vstack([rotation_matrix_2d((shape[0] / 2, shape[1] // 2), rotation, 1), [0, 0, 1]])


def _zoom(zoom: Sequence[float], shape: Sequence[int]) -> np.ndarray:
    return np.vstack([rotation_matrix_2d((shape[0] / 2, shape[1] // 2), 0, zoom[0]), [0, 0, 1]])


def _translation(shift: Sequence[float]) -> np.ndarray:
    return np.array([[1, 0, shift[0]], [0, 1, shift[1]], [0, 0, 1]])


def _shear(angle: float) -> np.ndarray:
    theta = (np.pi * angle) / 180
    return np.array([[1, -np.sin(theta), 0], [0, np.cos(theta), 0], [0, 0, 1]])


@dataclass(frozen=True, eq=False)
class AugmentationDraw:
    """The random values of one augmentation (:func:`draw_augmentation`)."""

    flip: tuple[bool, bool, bool] | None = None
    affine: bool = False
    rotate: float | None = None
    shift: tuple[float, float] | None = None
    shear: float | None = None
    zoom: tuple[float, float] | None = None
    elastic: tuple[float, float] | None = None
    noise: tuple[np.ndarray, np.ndarray] | None = None
    gamma: float | None = None

    def affine_matrix(self, shape: Sequence[int]) -> np.ndarray:
        """The 3 x 3 float32 affine map: rotation, translation, shear, zoom, each left-multiplied in that order."""
        final = np.eye(3)
        for present, matrix in ((self.rotate is not None, lambda: _rotation(self.rotate, shape)),
                                (self.shift is not None, lambda: _translation(self.shift)),
                                (self.shear is not None, lambda: _shear(self.shear)),
                                (self.zoom is not None, lambda: _zoom(self.zoom, shape))):
            if present:
                final = np.dot(matrix(), final)
        return final.astype(np.float32)


def draw_augmentation(aug: Mapping, shape: Sequence[int], rng: np.random.RandomState) -> AugmentationDraw:
    """Draw one augmentation's values from ``rng`` in a fixed order: flips (enabled axes only), rotation, the two
    shifts, shear, zoom, the two elastic noise fields ``[H, W]``, gamma."""
    fields: dict = {}
    if "flip" in aug:
        cfg = aug["flip"]
        p = cfg.get("p", 0.5)
        fields["flip"] = tuple(bool(cfg.get(axis, True)) and bool(rng.random_sample() < p) for axis in ("h", "v", "t"))
    if "affine" in aug:
        cfg = aug["affine"]
        fields["affine"] = True
        if cfg.get("rotate"):
            fields["rotate"] = rng.uniform(-cfg["rotate"], cfg["rotate"])
        if cfg.get("shift"):
            tx = rng.uniform(-cfg["shift"][0], cfg["shift"][0])
            ty = rng.uniform(-cfg["shift"][1], cfg["shift"][1])
            fields["shift"] = (tx, ty)
        if cfg.get("shear"):
            fields["shear"] = rng.uniform(-cfg["shear"], cfg["shear"])
        if cfg.get("scale"):
            low, high = cfg["scale"]
            sx = rng.uniform(low, high)
            fields["zoom"] = (sx, sx if cfg.get("scale_iso", True) else rng.uniform(low, high))
    if "elastic" in aug:
        fields["elastic"] = (aug["elastic"]["alpha"], aug["elastic"]["sigma"])
        fields["noise"] = (rng.random_sample(tuple(shape[:2])), rng.random_sample(tuple(shape[:2])))
    gamma_range = aug.get("gamma_range")
    if gamma_range:
        fields["gamma"] = rng.random_sample() * (gamma_range[1] - gamma_range[0]) + gamma_range[0]
    return AugmentationDraw(**fields)


def _flip(image: np.ndarray, outcomes: Sequence[bool]) -> np.ndarray:
    rows, cols, depth = outcomes
    if rows:
        image = image[::-1, ...]
    if cols:
        image = image[:, ::-1, ...]
    if depth:
        image = image[..., ::-1]
    return image


def _affine(image: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    shape = image.shape
    squeezed = np.squeeze(image)
    warped = warp_affine_bilinear(squeezed.reshape(squeezed.shape[:2] + (-1,)), np.asarray(matrix)[:2])
    return warped.reshape(squeezed.shape).reshape(shape)


def _elastic(image: np.ndarray, alpha: float, sigma: float, noise: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    shape = image.shape
    size, rest = shape[:2], shape[2:]
    ksize = int(4 * sigma) | 1
    dx = gaussian_blur(noise[0] * 2 - 1, ksize, sigma) * alpha
    dy = gaussian_blur(noise[1] * 2 - 1, ksize, sigma) * alpha
    dx = np.broadcast_to(dx.astype(np.float32).reshape(size + (1,) * len(rest)), shape)
    dy = np.broadcast_to(dy.astype(np.float32).reshape(size + (1,) * len(rest)), shape)
    coord = np.meshgrid(*[np.arange(n) for n in (shape[1], shape[0]) + rest])
    indices = [np.reshape(e + de, (-1, 1))
               for e, de in zip([coord[1], coord[0]] + list(coord[2:]), [dy, dx] + [0] * len(rest), strict=True)]
    return ndimage.map_coordinates(image, indices, order=1, mode="reflect").reshape(shape)


def _gamma(image: np.ndarray, gamma: float) -> np.ndarray:
    low = image.min()
    spread = image.max() - low + 1e-5
    image = image - low + 1e-5
    image = spread * np.power(image * 1.0 / spread, gamma)
    return image + low


def transform_with_label(comp: np.ndarray, draw: AugmentationDraw, *, image_channels: int = 1,
                         classes: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Apply a draw to ``comp`` ``[H, W, image_channels + 1]`` (image channels, then an integer label) and return
    ``(image [H, W, image_channels], label [H, W, 1] int64)``."""
    comp = np.array(comp, copy=True)
    if comp.shape[-1] != image_channels + 1:
        raise ValueError("comp must hold the image channels and one label channel")
    onehot = np.float32(np.arange(classes) == comp[..., image_channels][..., None])
    comp = np.concatenate([comp[..., :image_channels], onehot], -1)
    if draw.flip is not None:
        comp = _flip(comp, draw.flip)
    if draw.affine:
        comp = _affine(comp, draw.affine_matrix(comp.shape[:2]))
    if draw.elastic is not None:
        comp = _elastic(comp, draw.elastic[0], draw.elastic[1], draw.noise)
    labels = np.rint(comp[..., image_channels:])
    if labels.max() > 1:
        raise ValueError("a one-hot label above 1 after the geometric transform")
    image = comp[..., :image_channels]
    if draw.gamma is not None:
        image = _gamma(image, draw.gamma)
    return image, np.expand_dims(np.argmax(labels, axis=-1), -1)


def augment_pair(image: np.ndarray, mask: np.ndarray, rng: np.random.RandomState,
                 aug: Mapping = SABS_AUG) -> tuple[np.ndarray, np.ndarray]:
    """One augmentation of a slice ``[H, W]`` and its mask: ``(image [1, H, W] float32, mask [1, H, W] float32 in
    {0, 1})``; the values are drawn from ``rng``."""
    x = np.asarray(image, dtype=np.float32)
    m = np.asarray(mask)
    if x.ndim != 2 or m.shape != x.shape:
        raise ValueError(f"expected a slice [H, W] and its mask, not {x.shape} / {m.shape}")
    comp = np.stack([x, (m > 0.5).astype(np.float32)], axis=-1)
    out, label = transform_with_label(comp, draw_augmentation(aug, comp.shape, rng))
    return np.transpose(out, (2, 0, 1)), (label[..., 0] == 1).astype(np.float32)[None]
