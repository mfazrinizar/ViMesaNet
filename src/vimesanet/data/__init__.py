# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Few-shot medical segmentation data: the datasets, their preparation from the public raw releases, loading and
normalisation, folds, the evaluation settings, the pseudo-labels and the training episodes.

    datasets     CHAOST2 (Abd-MRI), SABS (Abd-CT) and CMR (Card-MRI): label coding, classes, groups, fold layout
    prepare      raw releases -> prepared volumes (NIfTI) and the class-slice index
    volumes      reading prepared volumes; a fold's scans as the model reads them
    normalize    per-volume z-score and CT statistics, summed in a pinned order
    folds        SSL-ALPNet and ADNet-line folds
    settings     Setting 1, strict and lenient Setting 2: test classes and admissible training slices
    augment      the slice augmentation (affine, elastic, gamma)
    gin_ipa      GIN-IPA appearance randomisation
    supervoxels  the supervoxel pseudo-labels (3-D Felzenszwalb) and their strict Setting 2 form
    cross_scan   label-free supervoxel pairs between training scans
    episodes     the self-supervised training episodes
"""
from .datasets import CHAOST2, CMR, DATASETS, SABS, DatasetSpec, dataset
from .episodes import EpisodeSettings, EpisodeStream
from .folds import Fold, adnet_folds, leakage, sslalpnet_folds, training_folds
from .normalize import ct_statistics, normalize_volume, pinned_sum, zscore
from .settings import admissible_slices, excluded_classes, scored_classes
from .volumes import FoldVolumes, PreparedDataset, read_volume

__all__ = [
    "CHAOST2", "CMR", "DATASETS", "SABS", "DatasetSpec", "EpisodeSettings", "EpisodeStream", "Fold", "FoldVolumes",
    "PreparedDataset", "admissible_slices", "adnet_folds", "ct_statistics", "dataset", "excluded_classes", "leakage",
    "normalize_volume", "pinned_sum", "read_volume", "scored_classes", "sslalpnet_folds", "training_folds", "zscore",
]
