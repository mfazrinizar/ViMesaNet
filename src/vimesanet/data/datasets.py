# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# Modified from SSL-ALPNet (https://github.com/cheng-01037/Self-supervised-Fewshot-Medical-Image-Segmentation):
# the label names and the fold blocks. Copyright (c) 2020 Cheng. Licensed under the MIT License.
# and from ADNet (https://github.com/sha168/ADNet): the CHAOST2 and CMR fold sets. Licensed under the MIT License.
# and from CAT-Net (https://github.com/hust-linyi/CAT-Net): the SABS fold sets. Licensed under the Apache License,
# Version 2.0.
# ------------------------------------------------------------------------
"""The benchmark datasets: label coding, test classes, Setting 2 groups and fold layout.

=========  ========================================  ==========================================  =====================
dataset    benchmark                                 classes (label value: name)                 folds
=========  ========================================  ==========================================  =====================
CHAOST2    Abd-MRI (CHAOS T2-SPIR, 20 scans)         1 liver, 2 right kidney, 3 left kidney,      blocks of 4 scans
                                                     4 spleen
SABS       Abd-CT (Synapse multi-organ / BTCV, 30)   6 liver, 2 right kidney, 3 left kidney,      blocks of 6 scans
                                                     1 spleen
CMR        Card-MRI (MS-CMRSeg bSSFP, 35 scans)      1 LV-MYO, 2 LV-BP, 3 RV                      blocks of 7 scans
=========  ========================================  ==========================================  =====================

Setting 2 tests one group at a time: ``lower`` (the kidneys) or ``upper`` (liver and spleen).
"""
from __future__ import annotations

from dataclasses import dataclass, field

ORGANS = ("liver", "right_kidney", "left_kidney", "spleen")


@dataclass(frozen=True)
class DatasetSpec:
    """Label coding and split constants of one dataset.

    Attributes:
        name: dataset name.
        modality: ``"MR"`` or ``"CT"``.
        folder: the prepared volumes' folder, relative to the prepared root.
        label_names: label value -> the name the class-slice index (``classmap_1.json``) uses.
        classes: the test classes, in reporting order.
        class_names: label value -> reported class name.
        groups: Setting 2 test groups (name -> label values).
        sep: block boundaries of the SSL-ALPNet folds over the id-sorted scans.
        fold_sets: positions (in the id-sorted scans) held out by each ADNet-line fold.
        classmap_rule: how the class-slice index lists a slice (``"chaost2"`` or ``"sabs"``).
        training_folds: the fold rule of the training splits (``"sslalpnet"`` or ``"adnet"``).
    """

    name: str
    modality: str
    folder: str
    label_names: tuple[str, ...]
    classes: tuple[int, ...]
    class_names: dict[int, str] = field(hash=False)
    groups: dict[str, tuple[int, ...]] = field(hash=False)
    sep: tuple[int, ...]
    fold_sets: tuple[frozenset[int], ...]
    classmap_rule: str
    training_folds: str = "sslalpnet"

    @property
    def scans(self) -> int:
        return self.sep[-1]

    def class_name(self, class_id: int) -> str:
        return self.class_names[int(class_id)]

    def group_classes(self, group: str) -> tuple[int, ...]:
        if group not in self.groups:
            raise ValueError(f"{self.name} has no Setting 2 group {group!r}; choose from {sorted(self.groups)}")
        return self.groups[group]


CHAOST2 = DatasetSpec(
    name="CHAOST2", modality="MR", folder="CHAOST2/chaos_MR_T2_normalized",
    label_names=("BG", "LIVER", "RK", "LK", "SPLEEN"),
    classes=(1, 2, 3, 4),
    class_names={1: "liver", 2: "right_kidney", 3: "left_kidney", 4: "spleen"},
    groups={"lower": (2, 3), "upper": (1, 4)},
    sep=(0, 4, 8, 12, 16, 20),
    fold_sets=(frozenset(range(0, 5)), frozenset(range(4, 9)), frozenset(range(8, 13)), frozenset(range(12, 17)),
               frozenset(range(16, 20)) | {0}),
    classmap_rule="chaost2",
)

SABS = DatasetSpec(
    name="SABS", modality="CT", folder="SABS/sabs_CT_normalized",
    label_names=("BGD", "SPLEEN", "KID_R", "KID_l", "GALLBLADDER", "ESOPHAGUS", "LIVER", "STOMACH", "AORTA", "IVC",
                 "PS_VEIN", "PANCREAS", "AG_R", "AG_L"),
    classes=(6, 2, 3, 1),
    class_names={6: "liver", 2: "right_kidney", 3: "left_kidney", 1: "spleen"},
    groups={"lower": (2, 3), "upper": (1, 6)},
    sep=(0, 6, 12, 18, 24, 30),
    fold_sets=(frozenset(range(0, 7)), frozenset(range(6, 13)), frozenset(range(12, 19)), frozenset(range(18, 25)),
               frozenset(range(24, 30)) | {0}),
    classmap_rule="sabs",
)

CMR = DatasetSpec(
    name="CMR", modality="MR", folder="CMR/cmr_MR_normalized",
    label_names=("BG", "LV-MYO", "LV-BP", "RV"),
    classes=(1, 2, 3),
    class_names={1: "lv-myo", 2: "lv-bp", 3: "rv"},
    groups={},
    sep=(0, 7, 14, 21, 28, 35),
    fold_sets=(frozenset(range(0, 8)), frozenset(range(7, 15)), frozenset(range(14, 22)), frozenset(range(21, 29)),
               frozenset(range(28, 35)) | {0}),
    classmap_rule="sabs",
    training_folds="adnet",
)

DATASETS: dict[str, DatasetSpec] = {spec.name: spec for spec in (CHAOST2, SABS, CMR)}


def dataset(name: str) -> DatasetSpec:
    """The spec of a dataset name."""
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; choose from {sorted(DATASETS)}")
    return DATASETS[name]
