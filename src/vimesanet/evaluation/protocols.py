# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# Modified from SSL-ALPNet (https://github.com/cheng-01037/Self-supervised-Fewshot-Medical-Image-Segmentation)
# Copyright (c) 2020 Cheng. Licensed under the MIT License.
# and from ADNet (https://github.com/sha168/ADNet). Licensed under the MIT License.
# ------------------------------------------------------------------------
"""Evaluation protocols: which query slices are scored, and with which support slice.

Every protocol is 1-way: each class is a binary task, scored by a 3-D Dice per query scan over its scored slices.
The support slices sit at fractions ``p_k = 1/6, 1/2, 5/6`` of the support scan's class slices (index ``int(p_k n)``).

- ``EP1`` (SSL-ALPNet evaluation; strict Setting 2): every query slice ``z_min <= z <= z_max`` of the class's extent in
  the query scan is scored, empty slices inside the extent included. Chunk ``k = int((z - z_min) // ((z_max - z_min) /
  3))`` (clamped to [0, 2]) is segmented with support slice ``k`` of the class-slice index ``classmap_1.json``. Folds:
  :func:`~vimesanet.data.folds.sslalpnet_folds`.
- ``EP1-ADNet`` (the published protocol of the ADNet line; Setting 1, lenient Setting 2, Card-MRI, cross-domain): only
  the query's labelled slices are scored; they are cut into three chunks by count (``np.linspace(0, n, 4)``), chunk
  ``k`` segmented with support slice ``k`` of the support's labelled slices. A plan with an empty chunk (a query with
  fewer than three labelled slices, or a support without the class) is refused. Folds:
  :func:`~vimesanet.data.folds.adnet_folds` with support index 2.
- ``EP2`` (ADNet): the support's middle labelled slice segments every slice of the query volume.

The labels that choose the scored slices are the stored label volumes (SABS: 257 x 257); the model reads the
``[:256, :256]`` crop and predicts background outside it.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import numpy as np

from ..data.datasets import DatasetSpec
from ..data.folds import Fold
from ..data.volumes import build_classmap

PROTOCOLS = ("EP1", "EP1-ADNet", "EP2")
__all__ = ["CHUNKS", "PROTOCOLS", "PlanEntry", "build_classmap", "ep1_chunk", "fold_plan", "labelled_slices",
           "plan_ep1", "plan_ep1_adnet", "plan_ep2", "support_fractions"]
CHUNKS = 3


class PlanEntry(NamedTuple):
    """One scored query slice and its support (``support_scans[i]`` slice ``support_zs[i]`` for each shot)."""

    query_scan: str
    z: int
    chunk: int
    support_scans: tuple[str, ...]
    support_zs: tuple[int, ...]


def support_fractions(n_part: int = CHUNKS) -> list[float]:
    """``p_k`` of the support positions (the float expression of the references: for three chunks ``p_2`` is one ulp
    above 5/6, which decides ``int(p_2 n)`` for n = 18, 30, 36, ...)."""
    if n_part < 1:
        raise ValueError("n_part must be >= 1")
    if n_part == 1:
        return [0.5]
    half_part = 1 / (n_part * 2)
    part_interval = (1.0 - 1.0 / n_part) / (n_part - 1)
    return [half_part + part_interval * ii for ii in range(n_part)]


def ep1_chunk(z: int, z_min: int, z_max: int, n_part: int = CHUNKS) -> int:
    """EP1's chunk of query slice ``z`` (float floor division, clamped; a one-slice extent gives chunk 0)."""
    z, z_min, z_max = int(z), int(z_min), int(z_max)
    try:
        part = int((z - z_min) // ((z_max - z_min) / n_part))
    except ZeroDivisionError:
        part = 0
    return min(max(part, 0), n_part - 1)


def labelled_slices(label_volume: np.ndarray, class_id: int) -> list[int]:
    """The slices of a ``[Z, H, W]`` label volume holding the class, in z order."""
    return np.flatnonzero(np.any(np.asarray(label_volume) == class_id, axis=(1, 2))).tolist()


def plan_ep1(class_slices: Mapping[str, Sequence[int]], query_scans: Sequence[str], support_scans: Sequence[str],
             n_part: int = CHUNKS) -> list[PlanEntry]:
    """EP1 (module docstring); ``class_slices`` is ``classmap_1[label name]`` (scan id -> slices holding the class)."""
    for scan in support_scans:
        if not class_slices[scan]:
            raise ValueError(f"support scan {scan!r} holds no slice of the class")
    supports = [tuple(int(class_slices[s][int(p * len(class_slices[s]))]) for s in support_scans)
                for p in support_fractions(n_part)]
    plan = []
    for scan in query_scans:
        if scan in support_scans:
            continue
        zlist = class_slices[scan]
        if not zlist:
            raise ValueError(f"query scan {scan!r} holds no slice of the class")
        z_min, z_max = int(min(zlist)), int(max(zlist))
        for z in range(z_min, z_max + 1):
            chunk = ep1_chunk(z, z_min, z_max, n_part)
            plan.append(PlanEntry(str(scan), z, chunk, tuple(support_scans), supports[chunk]))
    return plan


def _support_positions(labelled: Sequence[int], n_shot: int) -> tuple[int, ...]:
    if not labelled:
        raise ValueError("the support scan holds no slice of the class")
    positions = (np.array(support_fractions(n_shot)) * len(labelled)).astype("int")
    return tuple(int(labelled[i]) for i in positions)


def plan_ep1_adnet(labelled: Mapping[str, Sequence[int]], query_scans: Sequence[str], support_scan: str,
                   n_part: int = CHUNKS) -> list[PlanEntry]:
    """EP1-ADNet (module docstring); ``labelled`` maps each scan to its labelled slices. Refuses a plan with an empty
    chunk."""
    if support_scan in query_scans:
        raise ValueError("the support scan is among the queries")
    supports = _support_positions(labelled[support_scan], n_part)
    plan = []
    for scan in query_scans:
        zlist = labelled[scan]
        bounds = np.linspace(0, len(zlist), n_part + 1).astype("int")
        empty = [k for k in range(n_part) if bounds[k] == bounds[k + 1]]
        if empty:
            raise ValueError(f"query scan {scan!r} holds {len(zlist)} labelled slice(s): chunk(s) {empty} would be "
                             "empty")
        for chunk in range(n_part):
            for i in range(bounds[chunk], bounds[chunk + 1]):
                plan.append(PlanEntry(str(scan), int(zlist[i]), chunk, (support_scan,), (supports[chunk],)))
    return plan


def plan_ep2(labelled: Mapping[str, Sequence[int]], query_scans: Sequence[str], support_scan: str,
             n_slices: Mapping[str, int]) -> list[PlanEntry]:
    """EP2 (module docstring): every slice of each query volume, one support slice."""
    if support_scan in query_scans:
        raise ValueError("the support scan is among the queries")
    support_zs = _support_positions(labelled[support_scan], 1)
    return [PlanEntry(str(scan), z, 0, (support_scan,), support_zs)
            for scan in query_scans for z in range(int(n_slices[scan]))]


def fold_plan(protocol: str, fold: Fold, class_id: int, stored: Mapping[str, np.ndarray], spec: DatasetSpec, *,
              classmap: Mapping[str, Mapping[str, Sequence[int]]] | None = None) -> list[PlanEntry]:
    """The plan of one (fold, class): EP1 reads ``classmap`` (``classmap_1.json``), the other protocols the stored
    label volumes ``stored`` (scan -> ``[Z, H, W]``)."""
    if protocol not in PROTOCOLS:
        raise ValueError(f"protocol must be one of {PROTOCOLS}")
    if protocol == "EP1":
        if classmap is None:
            raise ValueError("EP1 needs the class-slice index classmap_1.json")
        return plan_ep1(classmap[spec.label_names[class_id]], fold.queries, fold.support)
    if len(fold.support) != 1:
        raise ValueError(f"{protocol} takes one support scan")
    support = fold.support[0]
    labelled = {s: labelled_slices(stored[s], class_id) for s in (*fold.queries, support)}
    if protocol == "EP1-ADNet":
        return plan_ep1_adnet(labelled, fold.queries, support)
    return plan_ep2(labelled, fold.queries, support, {s: int(np.asarray(stored[s]).shape[0]) for s in fold.queries})
