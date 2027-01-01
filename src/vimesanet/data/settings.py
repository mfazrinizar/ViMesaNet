# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# Modified from SSL-ALPNet (https://github.com/cheng-01037/Self-supervised-Fewshot-Medical-Image-Segmentation):
# the strict exclusion of training slices. Copyright (c) 2020 Cheng. Licensed under the MIT License.
# and from CAT-Net (https://github.com/hust-linyi/CAT-Net): the lenient exclusion. Licensed under the Apache
# License, Version 2.0.
# ------------------------------------------------------------------------
"""The evaluation settings: which classes a model is tested on, and which training slices it may see.

==============  ======================================================  ==========================================
setting         training slices                                         test classes
==============  ======================================================  ==========================================
``s1``          every slice of every training scan (no label is read)   all classes of the dataset
``strict``      slices holding no class of the test group (the           the group's classes (``lower``: kidneys,
                SSL-ALPNet rule: a slice is removed if it holds ANY      ``upper``: liver and spleen); one model per
                class of the group)                                      group
``lenient``     slices that do not hold all four organs (a slice is      all four organs; one model
                removed only if it holds EVERY organ)
==============  ======================================================  ==========================================

A slice "holds" a class when the class-slice index ``classmap_1.json`` lists it (at least one pixel of the class in
the stored label slice). In the strict and lenient settings the labels enter training only through this selection.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

from .datasets import ORGANS, DatasetSpec

SETTINGS = ("s1", "strict", "lenient")


def _check(spec: DatasetSpec, setting: str, group: str | None) -> None:
    if setting not in SETTINGS:
        raise ValueError(f"setting must be one of {SETTINGS}, not {setting!r}")
    if setting == "strict":
        spec.group_classes(group)
    elif group is not None:
        raise ValueError(f"the {setting} setting has no test group")
    if setting == "lenient" and tuple(spec.class_name(c) for c in spec.classes) != ORGANS:
        raise ValueError(f"the lenient setting is defined on the four abdominal organs, not on {spec.name}")


def scored_classes(spec: DatasetSpec, setting: str, group: str | None = None) -> tuple[int, ...]:
    """The classes a model of ``setting`` (and ``group``) is tested on, in reporting order."""
    _check(spec, setting, group)
    if setting == "strict":
        held = set(spec.group_classes(group))
        return tuple(c for c in spec.classes if c in held)
    return tuple(spec.classes)


def excluded_classes(spec: DatasetSpec, setting: str, group: str | None = None) -> tuple[int, ...]:
    """The classes whose slices are removed from training (strict: the group; lenient: the four organs together)."""
    _check(spec, setting, group)
    if setting == "s1":
        return ()
    return scored_classes(spec, setting, group)


def admissible_slices(classmap: Mapping[str, Mapping[str, Sequence[int]]], spec: DatasetSpec, setting: str,
                      n_slices: Mapping[str, int], *, group: str | None = None,
                      scans: Iterable[str] | None = None) -> dict[str, list[int]]:
    """Training slices admissible under ``setting``: scan id -> ascending slice indices (module docstring).

    ``classmap`` is ``classmap_1.json`` (label name -> scan id -> slices holding the class); ``n_slices`` gives each
    training scan's slice count."""
    excluded = excluded_classes(spec, setting, group)
    names = [spec.label_names[c] for c in excluded]
    combine = all if setting == "lenient" else any
    out = {}
    for scan in (n_slices if scans is None else scans):
        held = [{int(z) for z in classmap[name][str(scan)]} for name in names]
        out[str(scan)] = [z for z in range(int(n_slices[scan]))
                          if not held or not combine(z in members for members in held)]
    return out
