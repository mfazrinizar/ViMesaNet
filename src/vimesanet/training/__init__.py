# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Training of ViMesaNet-IC on self-supervised supervoxel episodes.

    config      the options of one training run
    trainer     the run: data, episodes, model, steps, checkpoints and the final weights (:func:`train`)
    optim       the AdamW parameter groups and the learning-rate schedule
    ema         the moving average of the weights
    checkpoint  resumable training checkpoints
    losses      the segmentation loss, shared with test-time adaptation
"""
from .config import TrainConfig
from .ema import EMA, ema_decay
from .losses import combine_passes, passes_loss, segmentation_loss
from .optim import build_optimizer, lr_factor, parameter_groups
from .trainer import train, training_step

__all__ = [
    "EMA", "TrainConfig", "build_optimizer", "combine_passes", "ema_decay", "lr_factor", "parameter_groups",
    "passes_loss", "segmentation_loss", "train", "training_step",
]
