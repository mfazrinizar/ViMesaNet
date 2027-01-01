# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
from __future__ import annotations

import numpy as np
import pytest
import torch

from vimesanet.adaptation import AdaptationForm, ReadPoint
from vimesanet.data import CHAOST2, Fold, FoldVolumes
from vimesanet.evaluation import (
    build_classmap,
    cell_value,
    class_values,
    decide,
    dice,
    ges_threshold,
    pooled_value,
    read_logits,
    results_table,
    run_value,
    score_fold,
    stored_logits,
    strict_unit,
)
from vimesanet.evaluation import decoding as D
from vimesanet.evaluation import protocols as P
from vimesanet.evaluation import scoring as SC
from vimesanet.models import build_model

TINY = dict(channels=(8, 16, 24, 32), depths=(1, 2, 3, 2), heads=2, head_dim=4, value_dims=(4, 8, 8))


def disc(size, centre, radius):
    rows, cols = np.mgrid[:size, :size]
    return ((rows - centre[0]) ** 2 + (cols - centre[1]) ** 2) <= radius ** 2


def test_protocol_constants():
    assert P.support_fractions(3) == [1 / 6, 0.5, 0.8333333333333334]
    assert P.support_fractions(3)[2] > 1 / 6 + 2 / 3
    assert [P.ep1_chunk(z, 10, 20) for z in (10, 13, 14, 16, 17, 20)] == [0, 0, 1, 1, 2, 2]
    assert P.ep1_chunk(5, 5, 5) == 0


def test_plans():
    classmap = {"LIVER": {"q": [4, 5, 7], "s": list(range(10, 28))}}
    plan = P.plan_ep1(classmap["LIVER"], ["q"], ["s"])
    assert [e.z for e in plan] == [4, 5, 6, 7] and [e.chunk for e in plan] == [0, 1, 2, 2]
    assert [e.support_zs for e in plan] == [(13,), (19,), (25,), (25,)]
    labelled = {"q": [2, 3, 4, 5, 6, 9, 11], "s": list(range(30, 48))}
    plan = P.plan_ep1_adnet(labelled, ["q"], "s")
    assert [e.chunk for e in plan] == [0, 0, 1, 1, 2, 2, 2] and plan[-1].support_zs == (45,)
    with pytest.raises(ValueError):
        P.plan_ep1_adnet({"q": [1, 2], "s": [3]}, ["q"], "s")
    ep2 = P.plan_ep2(labelled, ["q"], "s", {"q": 12})
    assert [e.z for e in ep2] == list(range(12)) and {e.support_zs for e in ep2} == {(39,)}


def test_classmap_rules():
    label = np.zeros((3, 4, 4), np.uint8)
    label[1, 0, 0], label[2, 1, 1] = 1, 4
    classmap = build_classmap({"7": label}, CHAOST2)
    assert classmap["LIVER"]["7"] == [1] and classmap["SPLEEN"]["7"] == [2] and classmap["BG"]["7"] == [1, 2]


def test_stored_logits_and_rules():
    logits = np.array([[1e-9, -1e-9, 70000.0, -3.0]], dtype=np.float32)
    stored = stored_logits(logits)
    assert ((stored > 0) == (logits > 0)).all() and stored[0, 2] == 65504.0
    assert D.repair(D.to_float16(logits)[0], logits > 0)[1] == 1
    rng = np.random.default_rng(0)
    truth = disc(64, (32, 30), 12)
    image = (truth * 2.0 + rng.standard_normal((64, 64)) * 0.1).astype(np.float32)
    logits = np.where(truth, 3.0, -3.0).astype(np.float32) + rng.standard_normal((64, 64)).astype(np.float32) * 0.5
    t, fell_back = ges_threshold(stored_logits(logits), image)
    assert not fell_back and -3 <= t <= 5
    prediction, chosen = decide("ges", logits, image)
    assert chosen == t and abs(int(prediction.sum()) - int(truth.sum())) < 0.2 * truth.sum()
    empty = np.full((64, 64), -10.0, np.float32)
    assert ges_threshold(empty, image) == (-2.0, True)
    assert decide("t0", logits, image)[1] == 0.0
    assert D.eet_threshold(stored_logits(logits), image) in D.EET_TAUS


def test_metrics_and_table():
    assert dice(5, 6, 4) == 100.0 and dice(0, 0, 0) == 100.0
    units = {(2104, 0, 0): 80.0, (2104, 0, 1): 82.0, (2104, 1, 0): 70.0, (2105, 0, 0): 90.0}
    cell = cell_value(units)
    assert cell["pairs"] == {(2104, 0): 81.0, (2104, 1): 70.0, (2105, 0): 90.0} and cell["mean"] == 241 / 3
    unit = strict_unit(dict(right_kidney=1.0, left_kidney=2.0), dict(liver=3.0, spleen=4.0))
    assert list(unit) == ["liver", "right_kidney", "left_kidney", "spleen"]
    table = results_table({"model": dict(liver=80.0, spleen=70.0)}, ["liver", "spleen"])
    assert "| model | 80.00 | 70.00 | 75.00 |" in table
    assert results_table({"m": dict(a=1.0)}, ["a"], fmt="csv").splitlines()[1] == "m,1.00,1.00"


@pytest.fixture(scope="module")
def synthetic_fold():
    rng = np.random.default_rng(0)
    images, labels = {}, {}
    for scan, shift in (("1", 0), ("2", 3), ("3", -2)):
        label = np.zeros((7, 64, 64), np.uint8)
        image = (rng.standard_normal((7, 64, 64)) * 0.3).astype(np.float32)
        for z in range(1, 6):
            organ = disc(64, (30 + shift, 32 + z), 6 + z)
            label[z][organ] = 1
            image[z][organ] += 1.5
        images[scan], labels[scan] = image, label
    volumes = FoldVolumes(images=images, labels=labels, stored=labels, ct_stats=None)
    fold = Fold(0, ("1", "2"), ("3",), (), "test")
    torch.manual_seed(0)
    backbone = dict(TINY, in_channels=1, stride1_channels=8, drop_path_rate=0.1, output_stride=16)
    model = build_model("vimesanet_s_ic", backbone=backbone, train_size=64, decoder_dim=16, head_widths=(8, 8),
                        read_value_dim=8, label_dim=4).eval()
    return model, volumes, fold


def test_score_fold_zero_form(synthetic_fold):
    model, volumes, fold = synthetic_fold
    scores = score_fold(model, volumes, fold, CHAOST2, [1], protocol="EP1-ADNet", forms=("zero",),
                        rules=("t0", "ges"), keep_logits=True)
    assert [r.query_scan for r in scores.rows] == ["1", "2"]
    row = scores.rows[0]
    assert row.zs == [1, 2, 3, 4, 5] and row.chunks == [0, 1, 1, 2, 2]
    image, mask = SC.support_arrays(volumes.images, volumes.labels, 1, ("3",), (row.supports[0][1][0],))
    logits = read_logits(model, image, mask, volumes.images["1"][[1]])
    assert row.tallies["zero"]["t0"]["pred"][0] == int((logits[0] > 0).sum())
    assert row.logits16["zero"].dtype == np.float16 and row.organ_px == [int((volumes.labels["1"][z] == 1).sum())
                                                                         for z in row.zs]
    assert set(class_values(scores.rows, "zero")) == {"liver"} and 0.0 <= run_value(scores.rows, "zero") <= 100.0
    assert pooled_value(scores.rows, "zero", "ges")["mean"] >= 0.0


def test_score_fold_with_adaptation(synthetic_fold):
    model, volumes, fold = synthetic_fold
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    tt = AdaptationForm("tt", steps=2, split=1, read=ReadPoint(2, "ema", 0.75))
    scores = score_fold(model, volumes, fold, CHAOST2, [1], protocol="EP1-ADNet", forms=("zero", tt),
                        extra_reads={"tt": [ReadPoint(1, "last", 0.75)]})
    assert all(torch.equal(p, before[n]) for n, p in model.named_parameters())
    assert set(scores.rows[0].tallies) == {"zero", "tt", "tt@s1anc75"}
    assert len(scores.adaptations) == 6 and {a["form"] for a in scores.adaptations} == {"zero", "tt"}
    again = score_fold(model, volumes, fold, CHAOST2, [1], protocol="EP1-ADNet", forms=(tt,))
    assert again.rows[0].tallies["tt"] == scores.rows[0].tallies["tt"]
    ep1 = score_fold(model, volumes, fold, CHAOST2, [1], protocol="EP1", forms=("zero",),
                     classmap=build_classmap(volumes.stored, CHAOST2))
    assert [r.zs for r in ep1.rows] == [[1, 2, 3, 4, 5], [1, 2, 3, 4, 5]]


def test_phase_logits_visibility_and_alignment(monkeypatch):
    values = np.arange(2*16*19, dtype=np.float32).reshape(2,16,19)
    original = values.copy()
    calls = []

    def image_reader(model, image, mask, query):
        calls.append(query)
        np.testing.assert_array_equal(image, query[:1])
        np.testing.assert_array_equal(mask, (image % 3 == 1).astype(np.float32))
        return query

    monkeypatch.setattr(SC, "read_logits", image_reader)
    mask = (values[:1] % 3 == 1).astype(np.float32)
    actual = SC.phase_logits(None, values[:1], mask, values)
    np.testing.assert_array_equal(actual, original)
    assert len(calls) == 5 and actual.dtype == np.float32
    np.testing.assert_array_equal(calls[1], original[..., ::-1])
    np.testing.assert_array_equal(calls[2][:, :9, :9], np.broadcast_to(original[:, :1, :1], (2, 9, 9)))
    np.testing.assert_array_equal(values, original)
    it = iter(range(1,6))
    monkeypatch.setattr(SC, "read_logits", lambda *args: np.full_like(values, next(it)))
    result = SC.phase_logits(None, values[:1], mask, values)
    assert np.all(result[:, :8, :11] == 3) and np.all(result[:, 8:, 11:] == 1.5)
    assert np.all(result[:, 8:, :11] == np.float32(8/3)) and np.all(result[:, :8, 11:] == np.float32(7/3))
