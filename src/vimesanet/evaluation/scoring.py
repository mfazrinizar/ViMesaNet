# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Scoring one fold of a few-shot model, with test-time support adaptation.

For every class: the protocol's plan (:mod:`vimesanet.evaluation.protocols`) gives one row per query scan (its scored
slices, each with a support slice). The scored slices of a row that share a support are read in batches of 16, in plan
order. Each distinct support slice is one adaptation unit: for every requested form the model is adapted on that
slice (:func:`vimesanet.adaptation.adapt`, with the class's support slices of the same support scan as the episodes'
slices and the adapted slice as ``own``), reads every batch that uses the slice with the form's read weights, and is
restored. The ``zero`` form reads the trained weights. No query image or label enters an adaptation.

Per scored slice the result keeps, for every read and decision rule (:mod:`vimesanet.evaluation.decoding`), the
predicted pixels and the true positives on the model's input crop, and the class's pixels (``organ_px``: on the
stored plane for the published protocol, on the crop for EP1, as the respective references count them).
"""
from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..adaptation import forms as F
from ..adaptation.seeds import adaptation_seed, support_key
from ..adaptation.trajectory import adapt, restore, use_weights
from ..data.datasets import DatasetSpec
from ..data.folds import Fold, adnet_folds, leakage, training_folds
from ..data.normalize import CROP
from ..data.volumes import FoldVolumes, PreparedDataset
from .decoding import RULES, decide, repair, to_float16
from .protocols import PlanEntry, fold_plan

BATCH = 16


class AdaptationError(RuntimeError):
    """An adaptation step was not finite under a policy that refuses it."""


@dataclass
class Row:
    """One (class, query scan) row: its scored slices and, per read name and rule, the per-slice tallies."""

    class_id: int
    class_name: str
    query_scan: str
    zs: list[int]
    chunks: list[int]
    supports: list[list]
    organ_px: list[int]
    truth_px: list[int]
    tallies: dict[str, dict[str, dict[str, list[int]]]] = field(default_factory=dict)
    thresholds: dict[str, dict[str, list[float]]] = field(default_factory=dict)
    logits16: dict[str, np.ndarray] = field(default_factory=dict)

    def record(self) -> dict:
        return dict(class_id=self.class_id, class_name=self.class_name, query_scan=self.query_scan, zs=self.zs,
                    chunks=self.chunks, supports=self.supports, organ_px=self.organ_px, truth_px=self.truth_px,
                    tallies=self.tallies, thresholds=self.thresholds)


@dataclass
class FoldScores:
    """The rows of one fold and the record of every adaptation."""

    protocol: str
    dataset: str
    fold: int
    salt: int
    rows: list[Row]
    adaptations: list[dict]

    def record(self) -> dict:
        return dict(protocol=self.protocol, dataset=self.dataset, fold=self.fold, salt=self.salt,
                    rows=[r.record() for r in self.rows], adaptations=self.adaptations)

    def save(self, path) -> None:
        """Write :meth:`record` as JSON."""
        Path(path).write_text(json.dumps(self.record()) + "\n")


def scoring_inputs(data: PreparedDataset, protocol: str, fold_index: int, *, cross_domain: bool = False,
                   size: int = CROP) -> tuple[Fold, FoldVolumes]:
    """The fold a protocol scores for a model trained on training fold ``fold_index`` of ``data``, and its scans as the
    model reads them (cropped to ``size``): EP1 scores the training fold's own split, EP1-ADNet and EP2 the ADNet-line
    fold of the same index (refused if it would leak into training). CT volumes are normalised with the training fold's
    statistics, except for a model trained on another dataset (``cross_domain``), which reads every volume by its own
    z-score."""
    ids = data.scan_ids()
    trained = training_folds(ids, data.spec)[fold_index]
    fold = trained if protocol == "EP1" else adnet_folds(ids, data.spec)[fold_index]
    problems = [] if cross_domain else leakage(fold, trained)
    if problems:
        raise ValueError("; ".join(problems))
    ct_stats = None if data.spec.modality == "MR" or cross_domain else data.ct_statistics(trained.train)
    return fold, data.volumes([*fold.queries, *fold.support], ct_stats=ct_stats, size=size)


@torch.no_grad()
def read_logits(model: nn.Module, support: np.ndarray, support_mask: np.ndarray, query: np.ndarray) -> np.ndarray:
    """The prediction's logits ``[N, H, W]`` (float32) of query slices ``[N, H, W]`` read with one support set
    ``[K, H, W]`` (and its masks)."""
    device = next(model.parameters()).device
    shots = torch.tensor(np.asarray(support)[None, :, None], dtype=torch.float32, device=device)
    masks = torch.tensor(np.asarray(support_mask)[None, :, None], dtype=torch.float32, device=device)
    images = torch.tensor(np.asarray(query)[:, None], dtype=torch.float32, device=device)
    logits = model.forward_cached(model.encode_support(shots, masks), images)
    out = logits[:, 0].cpu().numpy()
    if not np.isfinite(out).all():
        raise FloatingPointError("non-finite logits")
    return out


def phase_logits(model: nn.Module, support: np.ndarray, support_mask: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Fuse five two-pass reads using one set of adapted weights and the original grid.

    Inputs have shape [slices, height, width]. Every view transforms both sides
    and the support mask. Only pixels visible after inverse alignment contribute.
    """
    shape = query.shape[-2:]
    if query.ndim != 3 or support.ndim != 3 or support.shape != support_mask.shape or support.shape[-2:] != shape:
        raise ValueError("PF expects support and query slices on the same grid")
    if min(shape) <= 8:
        raise ValueError("PF translations require both spatial dimensions to exceed eight")
    total = np.zeros(query.shape, dtype=np.float64)
    count = np.zeros(shape, dtype=np.int64)
    for flip, dy, dx in ((False, 0, 0), (True, 0, 0), (False, 8, 8), (False, 8, 0), (False, 0, 8)):
        def view(x: np.ndarray) -> np.ndarray:
            if flip:
                return np.ascontiguousarray(x[..., ::-1])
            if not (dy or dx):
                return x
            padded = np.pad(x, ((0, 0), (dy, 0), (dx, 0)), mode="edge")
            return np.ascontiguousarray(padded[:, :shape[0], :shape[1]])

        out = read_logits(model, view(support), view(support_mask), view(query))
        if out.shape != query.shape:
            raise ValueError("PF requires dense query logits at input resolution")
        aligned = out[..., ::-1] if flip else out[:, dy:, dx:]
        h, w = aligned.shape[-2:]
        total[:, :h, :w] += aligned
        count[:h, :w] += 1
    return (total / count).astype(np.float32)


def support_arrays(images: Mapping[str, np.ndarray], labels: Mapping[str, np.ndarray], class_id: int,
                   scans: Sequence[str], zs: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """A support set ``[K, H, W]`` and its float32 masks from the model's inputs."""
    image = np.stack([np.asarray(images[s])[z] for s, z in zip(scans, zs, strict=True)])
    mask = np.stack([np.asarray(labels[s])[z] == class_id for s, z in zip(scans, zs, strict=True)]).astype(np.float32)
    return image, mask


@dataclass
class _Layout:
    rows: list[Row]
    batches: list[dict]
    arrays: dict[tuple, tuple[np.ndarray, np.ndarray]]
    units: list[dict]
    entries: list[tuple[np.ndarray, np.ndarray, tuple]]


def _layout(plan: Sequence[PlanEntry], class_id: int, spec: DatasetSpec, volumes: FoldVolumes, *, published: bool,
            batch: int) -> _Layout:
    """Rows, read batches, support arrays, the support slices handed to the adaptations and the adaptation units of
    one class (module docstring)."""
    by_scan: dict[str, dict[tuple, list[PlanEntry]]] = {}
    for e in plan:
        by_scan.setdefault(e.query_scan, {}).setdefault((tuple(e.support_scans), tuple(e.support_zs)), []).append(e)
    rows, batches, arrays, entries, seen, upto = [], [], {}, [], set(), {}
    for scan, groups in by_scan.items():
        zs, chunks, supports, at = [], [], [], 0
        r = len(rows)
        for key, group in groups.items():
            if key not in arrays:
                arrays[key] = support_arrays(volumes.images, volumes.labels, class_id, *key)
            image, mask = arrays[key]
            if image.shape[0] == 1 and key not in seen:
                entries.append((image[0], mask[0], key))
                seen.add(key)
            supports.append([list(key[0]), list(key[1]), sorted({e.chunk for e in group})])
            ez = [e.z for e in group]
            for start in range(0, len(ez), batch):
                batches.append(dict(row=r, key=key, zs=ez[start:start + batch], offset=at, scan=scan))
                at += len(ez[start:start + batch])
            zs += ez
            chunks += [e.chunk for e in group]
        for key in groups:
            upto.setdefault(key, len(entries))
        if len(set(zs)) != len(zs):
            raise ValueError(f"query scan {scan}: a slice is scored twice")
        organ = volumes.stored[scan] if published else volumes.labels[scan]
        crop = volumes.labels[scan]
        rows.append(Row(class_id=int(class_id), class_name=spec.class_name(class_id), query_scan=str(scan), zs=zs,
                        chunks=chunks, supports=supports,
                        organ_px=[int((organ[z] == class_id).sum()) for z in zs],
                        truth_px=[int((crop[z] == class_id).sum()) for z in zs]))
    units, by_key = [], {}
    for key, count in upto.items():
        image, mask = arrays[key]
        skey = support_key(image, mask)
        if skey in by_key:
            by_key[skey]["keys"].append(key)
            continue
        by_key[skey] = dict(skey=skey, key=key, keys=[key], upto=count if published else len(entries))
        units.append(by_key[skey])
    return _Layout(rows, batches, arrays, units, entries)


def _episode_slices(layout: _Layout, unit: dict) -> tuple[list[tuple[np.ndarray, np.ndarray]], int]:
    """The support slices handed to the unit's adaptation (those with a non-empty mask, and the unit's own slice) and
    the index of the unit's own slice."""
    own_key = (tuple(unit["key"][0]), tuple(unit["key"][1]))
    usable = [e for e in layout.entries[:unit["upto"]] if float(np.asarray(e[1]).sum()) > 0 or e[2] == own_key]
    index = [i for i, e in enumerate(usable) if e[2] == own_key]
    if len(index) != 1:
        raise ValueError(f"the support slice {own_key} is not among the class's support slices")
    return [(e[0], e[1]) for e in usable], index[0]


def _record_batch(row: Row, name: str, b: dict, logits: np.ndarray, truth: np.ndarray, images: np.ndarray,
                  rules: Sequence[str], keep_logits: bool) -> None:
    n = len(b["zs"])
    for rule in rules:
        slot = row.tallies.setdefault(name, {}).setdefault(rule, dict(pred=[None] * len(row.zs),
                                                                      tp=[None] * len(row.zs)))
        ts = row.thresholds.setdefault(name, {}).setdefault(rule, [None] * len(row.zs))
        for i in range(n):
            pred, t = decide(rule, logits[i], images[i])
            slot["pred"][b["offset"] + i] = int(np.count_nonzero(pred))
            slot["tp"][b["offset"] + i] = int(np.count_nonzero(pred & truth[i]))
            ts[b["offset"] + i] = t
    if keep_logits:
        held = row.logits16.setdefault(name, np.zeros((len(row.zs), *logits.shape[1:]), dtype=np.float16))
        held[b["offset"]:b["offset"] + n] = repair(to_float16(logits)[0], logits > 0)[0]


def read_names(adaptation_forms: Sequence[str], extra_reads: Mapping[str, Sequence[F.ReadPoint]] | None) -> dict:
    """``{read name: (form, read point)}``: each form's own read under the form's name, and every extra read point as
    ``"<form>@<read point>"``."""
    names = {}
    for name in adaptation_forms:
        spec = F.form(name)
        names[spec.name] = (spec, spec.read)
        for read in (extra_reads or {}).get(spec.name, ()):
            names[f"{spec.name}@{read.name}"] = (spec, read)
    return names


def score_fold(model: nn.Module, volumes: FoldVolumes, fold: Fold, spec: DatasetSpec, classes: Iterable[int], *,
               protocol: str = "EP1-ADNet", forms: Sequence[str] = ("zero", "tt"), salt: int = 0,
               classmap: Mapping | None = None, rules: Sequence[str] = ("t0",), batch: int = BATCH,
               recipe: F.Recipe | None = None, extra_reads: Mapping[str, Sequence[F.ReadPoint]] | None = None,
               phase_fusion: bool = False, keep_logits: bool = False, on_nonfinite: str | None = None,
               progress: Callable[[str], None] | None = None) -> FoldScores:
    """Score one fold (module docstring).

    Args:
        model: a ViMesaNet-IC holding the trained weights (restored after every adaptation).
        volumes: the fold's scans as the model reads them (:meth:`vimesanet.data.PreparedDataset.volumes`).
        fold: the protocol's fold (EP1: SSL-ALPNet; EP1-ADNet and EP2: ADNet line).
        spec: the dataset.
        classes: the classes to score, in order.
        protocol: ``"EP1"``, ``"EP1-ADNet"`` or ``"EP2"``.
        forms: adaptation forms (:data:`vimesanet.adaptation.FORMS`), each read with its own read point.
        salt: the adaptation draw (0 for the reported rows of Setting 1 and the lenient setting; 0, 1, 2 averaged for
            strict Setting 2).
        classmap: ``classmap_1.json`` (EP1 only).
        rules: decision rules (``"t0"``, ``"eet"``, ``"ges"``).
        extra_reads: further read points per form (e.g. the step-100 states), read under ``"<form>@<read>"``.
        phase_fusion: use five paired views for each read after adaptation.
        keep_logits: keep every read's logits as stored in half precision (``Row.logits16``).
        on_nonfinite: ``"kept"`` (read the trained weights, the EP1 rule) or ``"raise"`` (the published protocols'
            rule); default by protocol.
        progress: called with a line after every adaptation unit.
    """
    published = protocol != "EP1"
    on_nonfinite = on_nonfinite or ("raise" if published else "kept")
    if on_nonfinite not in ("kept", "raise"):
        raise ValueError("on_nonfinite must be 'kept' or 'raise'")
    if any(r not in RULES for r in rules):
        raise ValueError(f"rules must be among {RULES}")
    if set(fold.support) & set(fold.queries):
        raise ValueError("the support scan is among the queries")
    reads = read_names(forms, extra_reads)
    by_form: dict[str, tuple[F.AdaptationForm, list[tuple[str, F.ReadPoint]]]] = {}
    for name, (form_spec, read) in reads.items():
        by_form.setdefault(form_spec.name, (form_spec, []))[1].append((name, read))
    model.eval()
    model.requires_grad_(False)
    rows_out, records = [], []
    for class_id in classes:
        plan = fold_plan(protocol, fold, int(class_id), volumes.stored, spec, classmap=classmap)
        layout = _layout(plan, int(class_id), spec, volumes, published=published, batch=batch)
        for unit in layout.units:
            image, mask = layout.arrays[unit["key"]]
            if image.shape[0] != 1:
                raise ValueError("test-time adaptation reads one support slice at a time")
            slices, own = _episode_slices(layout, unit)
            used = [b for b in layout.batches if b["key"] in unit["keys"]]
            for form_name, (form_spec, names) in by_form.items():
                seed = adaptation_seed(unit["skey"], salt)
                adaptation = adapt(model, slices, own, form_spec, seed=seed, recipe=recipe)
                try:
                    if adaptation.nonfinite is not None and on_nonfinite == "raise":
                        raise AdaptationError(f"class {class_id}, support {unit['key']}: {adaptation.nonfinite}")
                    for name, read in names:
                        use_weights(model, adaptation.weights(read))
                        for b in used:
                            row = layout.rows[b["row"]]
                            images = np.asarray(volumes.images[b["scan"]])[b["zs"]]
                            reader = phase_logits if phase_fusion else read_logits
                            logits = reader(model, image, mask, images)
                            truth = np.asarray(volumes.labels[b["scan"]])[b["zs"]] == int(class_id)
                            _record_batch(row, name, b, logits, truth, images, rules, keep_logits)
                finally:
                    restore(model, adaptation)
                records.append(dict(_unit_record(unit, class_id), **adaptation.record()))
                if progress is not None:
                    progress(f"class {class_id} support {list(unit['key'][0])}{list(unit['key'][1])} {form_name}: "
                             f"{len(used)} batches read")
        for row in layout.rows:
            for name in reads:
                for rule in rules:
                    slot = row.tallies[name][rule]
                    if any(v is None for v in slot["pred"] + slot["tp"]):
                        raise RuntimeError(f"class {class_id} scan {row.query_scan}: a slice without a read")
        rows_out += layout.rows
    return FoldScores(protocol=protocol, dataset=spec.name, fold=fold.index, salt=int(salt), rows=rows_out,
                      adaptations=records)


def _unit_record(unit: dict, class_id: int) -> dict:
    return dict(class_id=int(class_id), support=[[list(k[0]), list(k[1])] for k in unit["keys"]],
                key=unit["skey"][:16])
