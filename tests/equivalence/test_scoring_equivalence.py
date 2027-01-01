# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""The scorer reproduces the reference scorer's rows: the CHAOST2 strict upper-group model's fold 0 under EP1 and
EP1-ADNet with the trained weights (the ``zero`` form): every row's scored slices, chunks and class pixels, and its
per-slice predicted and true-positive pixels (compared by their hashes; elsewhere than the goldens' environment, the
row's Dice within 0.5)."""
from __future__ import annotations

import golden as G
import pytest
import torch

from vimesanet.data import CHAOST2, PreparedDataset, adnet_folds, sslalpnet_folds
from vimesanet.evaluation import score_fold
from vimesanet.evaluation.metrics import row_dice
from vimesanet.weights import load_model, read_metadata

pytestmark = pytest.mark.equivalence


@pytest.mark.parametrize("protocol", ["EP1", "EP1-ADNet"])
def test_zero_form_rows(fewshot_weights, data_root, golden, protocol):
    expected = golden["scoring"]
    if read_metadata(fewshot_weights).get("source_state_sha256") != expected["weights"]:
        pytest.skip("the goldens were written for other weights")
    data = PreparedDataset(data_root, "CHAOST2")
    folds = (sslalpnet_folds if protocol == "EP1" else adnet_folds)(data.scan_ids(), CHAOST2)
    fold = folds[expected["fold"]]
    volumes = data.volumes([*fold.queries, *fold.support])
    previous = torch.get_num_threads()
    torch.set_num_threads(expected["environment"]["threads"])
    try:
        scores = score_fold(load_model(fewshot_weights), volumes, fold, CHAOST2, expected["classes"], protocol=protocol,
                            forms=("zero",), classmap=data.classmap())
    finally:
        torch.set_num_threads(previous)
    rows = expected[protocol]
    assert [(r.class_id, r.query_scan, G.values_sha256([r.zs, r.chunks, r.organ_px])) for r in scores.rows] == [
        (r["class_id"], r["query_scan"], r["plan_sha256"]) for r in rows]
    if G.same_environment(expected["environment"], expected["environment"]["threads"]):
        tallies = [r.tallies["zero"]["t0"] for r in scores.rows]
        assert [G.values_sha256([t["pred"], t["tp"]]) for t in tallies] == [r["tallies_sha256"] for r in rows]
    else:
        for mine, theirs in zip(scores.rows, rows, strict=True):
            assert abs(row_dice(mine, "zero") - theirs["dice"]) < 0.5
