# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Dice and its aggregation into the reported cells.

- Row (one class, one query scan): ``100 x 2 TP / (predicted + class pixels)`` summed over the row's scored slices.
- Class value of a run: the mean of its rows over the fold's query scans.
- Run value: the mean of the class values (Setting 1, lenient Setting 2, Card-MRI: every class of the run; strict
  Setting 2: the kidneys from the ``lower`` run and liver and spleen from the ``upper`` run of the same seed and fold,
  :func:`strict_unit`).
- Cell: per (seed, fold) the mean over the salts read, then the mean over the (seed, fold) pairs (:func:`cell_value`).
- Cross-domain (:func:`pooled_value`): per class the tallies pooled over the fold's query scans on the model's input
  crop, its Dice, then the mean over the classes.

Means are exact (``math.fsum``), so they do not depend on the order of the rows.
"""
from __future__ import annotations

import statistics as st
from collections.abc import Iterable, Mapping, Sequence

from .scoring import Row


def dice(tp: int, pred: int, organ_px: int) -> float:
    """``100 x 2 TP / (predicted + class pixels)``; 100 when both are empty."""
    return 100.0 * 2 * tp / (pred + organ_px) if pred + organ_px else 100.0


def row_tallies(row: Row, read: str, rule: str = "t0") -> dict:
    slot = row.tallies[read][rule]
    tp, pred = int(sum(slot["tp"])), int(sum(slot["pred"]))
    return dict(tp=tp, pred=pred, organ_px=int(sum(row.organ_px)), truth_px=int(sum(row.truth_px)))


def row_dice(row: Row, read: str, rule: str = "t0") -> float:
    t = row_tallies(row, read, rule)
    return dice(t["tp"], t["pred"], t["organ_px"])


def class_values(rows: Iterable[Row], read: str, rule: str = "t0") -> dict[str, float]:
    """Class name -> the mean row Dice over the query scans."""
    by: dict[str, list[float]] = {}
    for row in rows:
        by.setdefault(row.class_name, []).append(row_dice(row, read, rule))
    return {name: st.fmean(values) for name, values in by.items()}


def run_value(rows: Iterable[Row], read: str, rule: str = "t0", classes: Sequence[str] | None = None) -> float:
    """The mean of the class values (over ``classes``, default every class present)."""
    values = class_values(rows, read, rule)
    classes = list(values) if classes is None else list(classes)
    missing = [c for c in classes if c not in values]
    if missing:
        raise ValueError(f"no rows of {missing}")
    return st.fmean(values[c] for c in classes)


def strict_unit(lower: Mapping[str, float], upper: Mapping[str, float]) -> dict[str, float]:
    """The four organs of a strict Setting 2 unit: the kidneys from the ``lower`` run's class values, liver and spleen
    from the ``upper`` run's."""
    return dict(liver=upper["liver"], right_kidney=lower["right_kidney"], left_kidney=lower["left_kidney"],
                spleen=upper["spleen"])


def cell_value(units: Mapping[tuple[int, int, int], float]) -> dict:
    """The cell of unit values keyed ``(seed, fold, salt)``: per (seed, fold) pair the mean over its salts, then the
    mean over the pairs. Returns ``mean``, ``pairs`` and ``n_pairs``."""
    by: dict[tuple[int, int], list[float]] = {}
    for (seed, fold, _salt), value in units.items():
        by.setdefault((int(seed), int(fold)), []).append(float(value))
    pairs = {key: st.fmean(values) for key, values in sorted(by.items())}
    return dict(mean=st.fmean(pairs.values()) if pairs else None, pairs=pairs, n_pairs=len(pairs))


def pooled_value(rows: Iterable[Row], read: str, rule: str = "t0") -> dict:
    """The cross-domain value (module docstring): ``mean`` and per-class Dice of the pooled crop tallies."""
    pooled: dict[str, list[int]] = {}
    for row in rows:
        t = row_tallies(row, read, rule)
        p = pooled.setdefault(row.class_name, [0, 0, 0])
        p[0] += t["tp"]
        p[1] += t["pred"] - t["tp"]
        p[2] += t["truth_px"] - t["tp"]
    classes = {}
    for name, (tp, fp, fn) in pooled.items():
        if 2 * tp + fp + fn == 0:
            raise ValueError(f"0/0 pooled Dice of {name}")
        classes[name] = 100.0 * 2 * tp / (2 * tp + fp + fn)
    return dict(mean=st.fmean(classes.values()), classes=classes)


def results_table(results: Mapping[str, Mapping[str, float]], columns: Sequence[str], *, fmt: str = "markdown",
                  digits: int = 2) -> str:
    """A table of results: one row per entry of ``results`` (label -> column -> value), the given columns and their
    mean. ``fmt``: ``"markdown"`` or ``"csv"``."""
    header = ["", *columns, "Mean"]
    lines = []
    for label, values in results.items():
        cells = [values.get(c) for c in columns]
        mean = values.get("mean", st.fmean(cells) if cells and all(v is not None for v in cells) else None)
        lines.append([label, *("-" if v is None else f"{v:.{digits}f}" for v in (*cells, mean))])
    if fmt == "csv":
        return "\n".join(",".join(cells) for cells in [header, *lines]) + "\n"
    if fmt != "markdown":
        raise ValueError("fmt must be 'markdown' or 'csv'")
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|"]
    out += ["| " + " | ".join(cells) + " |" for cells in lines]
    return "\n".join(out) + "\n"
