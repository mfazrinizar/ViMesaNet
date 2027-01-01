# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Evaluation of the few-shot models.

    protocols  EP1, EP1-ADNet and EP2: scored slices, chunks and support slices
    scoring    one fold scored with test-time support adaptation, per-slice tallies per read and decision rule
    decoding   the per-slice decision rules (``t0``, ``ges``, ``eet``)
    metrics    Dice per row, class, run and cell; the cross-domain pooled value; results tables
"""
from .decoding import RULES, decide, edge_map, ges_threshold, stored_logits
from .metrics import cell_value, class_values, dice, pooled_value, results_table, row_dice, run_value, strict_unit
from .protocols import PROTOCOLS, PlanEntry, build_classmap, fold_plan
from .scoring import AdaptationError, FoldScores, Row, phase_logits, read_logits, score_fold, scoring_inputs

__all__ = [
    "PROTOCOLS", "RULES", "AdaptationError", "FoldScores", "PlanEntry", "Row", "build_classmap", "cell_value",
    "class_values", "decide", "dice", "edge_map", "fold_plan", "ges_threshold", "pooled_value", "phase_logits", "read_logits",
    "results_table", "row_dice", "run_value", "score_fold", "scoring_inputs", "stored_logits", "strict_unit",
]
