# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""The segmentation loss of ViMesaNet-IC, shared by training and test-time support adaptation.

Per forward pass: binary cross-entropy with logits (mean over pixels) plus the batch mean of a smoothed soft Dice loss
``1 - (2 sum(p y) + 1) / (sum p + sum y + 1)`` per sample, ``p = sigmoid(logits)``. The passes of the transductive read
are combined as ``(lambda (L_1 + ... + L_{P-1}) + L_P) / (1 + lambda (P - 1))`` (with ``lambda = 1`` and two passes,
the mean of the two).
"""
from __future__ import annotations

from collections.abc import Sequence

import torch.nn.functional as F
from torch import Tensor


def segmentation_loss(logits: Tensor, target: Tensor) -> Tensor:
    """BCE plus soft Dice of logits and a binary target, both ``[B, 1, H, W]``."""
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p = logits.sigmoid()
    dice = 1 - (2 * (p * target).flatten(1).sum(1) + 1) / (p.flatten(1).sum(1) + target.flatten(1).sum(1) + 1)
    return bce + dice.mean()


def combine_passes(losses: Sequence[Tensor], first_pass_weight: float = 1.0) -> Tensor:
    """The loss of every pass combined (module docstring)."""
    if len(losses) == 1:
        return losses[0]
    earlier = losses[0]
    for loss in losses[1:-1]:
        earlier = earlier + loss
    if first_pass_weight != 1.0:
        earlier = first_pass_weight * earlier
    return (1.0 / (1.0 + first_pass_weight * (len(losses) - 1))) * (earlier + losses[-1])


def passes_loss(passes: Sequence[Tensor], target: Tensor, first_pass_weight: float = 1.0) -> Tensor:
    """:func:`combine_passes` of :func:`segmentation_loss` over every pass's logits."""
    return combine_passes([segmentation_loss(logits, target) for logits in passes], first_pass_weight)
