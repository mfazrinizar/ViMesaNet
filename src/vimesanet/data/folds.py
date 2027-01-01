# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# Modified from SSL-ALPNet (https://github.com/cheng-01037/Self-supervised-Fewshot-Medical-Image-Segmentation)
# Copyright (c) 2020 Cheng. Licensed under the MIT License.
# and from ADNet (https://github.com/sha168/ADNet). Licensed under the MIT License.
# and from CAT-Net (https://github.com/hust-linyi/CAT-Net): the support index of the ADNet-line folds. Licensed
# under the Apache License, Version 2.0.
# ------------------------------------------------------------------------
"""Cross-validation folds over the id-sorted scans of a dataset.

- :func:`sslalpnet_folds` (the training folds of the abdominal models; the evaluation folds of EP1): fold ``k``
  holds out the circular block ``[sep[k], sep[k + 1] + 1)`` of the sorted ids; its last scan is the support, the others
  are queried, and every scan outside the block is training data (CHAOST2 15, SABS 23, CMR 27 training scans).
- :func:`adnet_folds` (the published protocol, EP1-ADNet): fold ``k`` holds out the positions ``fold_sets[k]``; in
  sorted order, the member at ``support_index`` (2) is the support and the other members are queried.

For CHAOST2 and SABS both rules hold out the same scans of a fold, so a model trained on SSL-ALPNet fold ``k`` is scored
on ADNet-line fold ``k`` without leakage (:func:`leakage`). For CMR the ADNet-line folds (support positions 2, 9, 16,
23, 29) are also the training folds.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from .datasets import DatasetSpec

SUPPORT_INDEX = 2


@dataclass(frozen=True)
class Fold:
    """One fold: its index, queried scans, support scan(s) and training scans (ids as strings)."""

    index: int
    queries: tuple[str, ...]
    support: tuple[str, ...]
    train: tuple[str, ...]
    rule: str

    @property
    def held_out(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys((*self.queries, *self.support)))


def sorted_ids(scan_ids: Iterable) -> list[str]:
    """Scan ids sorted as integers."""
    return sorted((str(s) for s in scan_ids), key=int)


def sslalpnet_folds(scan_ids: Iterable, spec: DatasetSpec) -> list[Fold]:
    """SSL-ALPNet folds (module docstring)."""
    ids = sorted_ids(scan_ids)
    if len(ids) != spec.scans:
        raise ValueError(f"{spec.name} has {spec.scans} scans, {len(ids)} were given")
    folds = []
    for k in range(len(spec.sep) - 1):
        block = [ids[i % len(ids)] for i in range(spec.sep[k], spec.sep[k + 1] + 1)]
        support = (block[-1],)
        folds.append(Fold(k, tuple(s for s in dict.fromkeys(block) if s not in support), support,
                          tuple(s for s in ids if s not in block), "sslalpnet"))
    return folds


def adnet_folds(scan_ids: Iterable, spec: DatasetSpec, support_index: int = SUPPORT_INDEX) -> list[Fold]:
    """ADNet-line folds with the support at ``support_index`` of each fold's sorted members (module docstring)."""
    ids = sorted_ids(scan_ids)
    if len(ids) != spec.scans:
        raise ValueError(f"{spec.name} has {spec.scans} scans, {len(ids)} were given")
    folds = []
    for k, positions in enumerate(spec.fold_sets):
        members = [s for i, s in enumerate(ids) if i in positions]
        support = members[support_index]
        folds.append(Fold(k, tuple(s for s in members if s != support), (support,),
                          tuple(s for i, s in enumerate(ids) if i not in positions), f"adnet_support{support_index}"))
    return folds


def training_folds(scan_ids: Iterable, spec: DatasetSpec) -> list[Fold]:
    """The folds the released models were trained on: SSL-ALPNet folds (CHAOST2, SABS) or ADNet-line folds (CMR)."""
    if spec.training_folds == "adnet":
        return adnet_folds(scan_ids, spec)
    return sslalpnet_folds(scan_ids, spec)


def leakage(evaluated: Fold, trained: Fold) -> list[str]:
    """Why scoring ``evaluated`` would leak into a model trained on ``trained`` (empty when it cannot): the training
    scans must be the same and the held-out scans the same."""
    problems = []
    if sorted_ids(evaluated.train) != sorted_ids(trained.train):
        problems.append(f"fold {evaluated.index}: the training scans differ from the trained fold's")
    if sorted_ids(evaluated.held_out) != sorted_ids(trained.held_out):
        problems.append(f"fold {evaluated.index}: the held-out scans differ from the trained fold's")
    return problems
