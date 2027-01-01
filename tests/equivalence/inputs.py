# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Fixed inputs of the equivalence checks (NumPy and torch only, so a reference implementation can import this file
too)."""
from __future__ import annotations

import hashlib

import numpy as np
import torch

THREADS = 4


def disc(size: int, centre: tuple[int, int], radius: int) -> torch.Tensor:
    rows = torch.arange(size, dtype=torch.float32)[:, None]
    cols = torch.arange(size, dtype=torch.float32)[None, :]
    return (((rows - centre[0]) ** 2 + (cols - centre[1]) ** 2) <= radius**2).to(torch.float32)


def fewshot_cases() -> dict[str, dict[str, torch.Tensor]]:
    """``one_shot``: one support slice read by two queries; ``three_shot``: three support slices read by 17 queries
    (not a multiple of the 16-slice evaluation batches); ``train``: a training batch of two episodes at 128 pixels."""
    g = torch.Generator().manual_seed(0)
    one_support = torch.randn(1, 1, 1, 256, 256, generator=g)
    one_mask = disc(256, (128, 110), 40)[None, None, None]
    one_query = torch.randn(2, 1, 256, 256, generator=g)
    three_support = torch.randn(1, 3, 1, 256, 256, generator=g)
    three_mask = torch.stack([disc(256, c, r) for c, r in (((100, 90), 30), ((140, 150), 45), ((128, 128), 20))])
    three_mask = three_mask[None, :, None]
    three_query = torch.randn(17, 1, 256, 256, generator=g)
    train_support = torch.randn(2, 1, 128, 128, generator=g)
    train_mask = torch.stack([disc(128, (60, 70), 25), disc(128, (64, 64), 12)])[:, None]
    train_query = torch.randn(2, 1, 128, 128, generator=g)
    train_target = torch.stack([disc(128, (58, 66), 22), disc(128, (70, 60), 15)])[:, None]
    return dict(
        one_shot=dict(support=one_support, mask=one_mask, query=one_query),
        three_shot=dict(support=three_support, mask=three_mask, query=three_query),
        train=dict(support=train_support, mask=train_mask, query=train_query, target=train_target),
    )


def imagenet_input() -> torch.Tensor:
    return torch.randn(2, 3, 224, 224, generator=torch.Generator().manual_seed(1))


TRAIN_SEED = 7


def train_loss(passes: list[torch.Tensor], target: torch.Tensor) -> torch.Tensor:
    """Mean over passes of BCE with logits plus soft Dice (a fixed objective for the gradient check)."""
    losses = []
    for logits in passes:
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
        prob = torch.sigmoid(logits)
        overlap = (prob * target).sum(dim=(1, 2, 3))
        dice = 1 - (2 * overlap + 1) / (prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + 1)
        losses.append(bce + dice.mean())
    return sum(losses) / len(losses)


def tensor_sha256(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


DECODING_SEED = 20261214


def decoding_cases(count: int = 32, size: int = 96) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic slices and logits ``[count, size, size]`` (float32) for the decision rules: elliptical regions with
    noisy, smoothly varying logits, a few slices without any positive candidate and a few beyond the float16 range."""
    rng = np.random.RandomState(DECODING_SEED)
    rows, cols = np.mgrid[:size, :size].astype(np.float64)
    images, logits = [], []
    for i in range(count):
        centre = rng.uniform(0.3 * size, 0.7 * size, size=2)
        radii = rng.uniform(0.08 * size, 0.28 * size, size=2)
        distance = np.sqrt(((rows - centre[0]) / radii[0]) ** 2 + ((cols - centre[1]) / radii[1]) ** 2)
        contrast = rng.uniform(0.5, 3.0)
        image = contrast * (distance <= 1.0) + 0.4 * rng.standard_normal((size, size)) + 0.2 * rows / size
        scale, offset = rng.uniform(2.0, 9.0), rng.uniform(-3.0, 3.0)
        logit = scale * (1.0 - distance) + offset + rng.uniform(0.2, 2.0) * rng.standard_normal((size, size))
        if i % 11 == 5:
            logit = -6.0 - np.abs(logit)
        if i % 13 == 7:
            logit = logit * 2.0e4
        images.append(image.astype(np.float32))
        logits.append(logit.astype(np.float32))
    return np.stack(images), np.stack(logits)
