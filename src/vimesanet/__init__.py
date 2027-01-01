# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""ViMesaNet: a hierarchical Mesa-layer vision backbone, and ViMesaNet-IC, its in-context few-shot segmentation model.

    ops         the Mesa recurrence (scan and chunked executions), conjugate gradient and the exact ridge solve
    layers      normalisations, feed-forward networks, stochastic depth and convolutional blocks
    models      ViMesa (the 2-D operator), ViMesaBlock, the ViMesaNet backbones (T, S, B) and ViMesaNet-IC
    weights     loading and saving released weights
    data        the few-shot medical datasets: preparation, loading, folds, settings, pseudo-labels, episodes
    adaptation  test-time support adaptation
    evaluation  evaluation protocols, scoring, decision rules and Dice aggregation
    training    training on self-supervised supervoxel episodes
    backends    optional execution backends (``backends.xla`` for Cloud TPU)
"""
from __future__ import annotations

__version__ = "0.1.0"
__all__ = ["__version__", "build_model", "list_models"]


def __getattr__(name: str):
    if name in ("build_model", "list_models"):
        from . import models
        return getattr(models, name)
    raise AttributeError(f"module 'vimesanet' has no attribute {name!r}")
