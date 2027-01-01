# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Test-time support adaptation reproduces the reference: the support keys and adaptation seeds of every adapted
support slice of the CHAOST2 strict upper-group model's fold 0 (they depend on every bit of the normalised slices; by
their hashes), a short TT adaptation of one support slice (every step's losses and gradient norms, the hash of its
slice pairs, the read weights and the read logits) and, with ``VIMESANET_FULL=1``, the full 200-step TT adaptation and
its row reads."""
from __future__ import annotations

import os

import golden as G
import numpy as np
import pytest
import torch

from vimesanet.adaptation import FORMS, AdaptationForm, ReadPoint, adapt, adaptation_seed, adapted
from vimesanet.data import CHAOST2, PreparedDataset, sslalpnet_folds
from vimesanet.evaluation.protocols import fold_plan
from vimesanet.evaluation.scoring import _episode_slices, _layout, read_logits
from vimesanet.weights import load_model, read_metadata

pytestmark = pytest.mark.equivalence


@pytest.fixture(scope="module")
def case(fewshot_weights, data_root, golden):
    expected = golden["adaptation"]
    if read_metadata(fewshot_weights).get("source_state_sha256") != expected["weights"]:
        pytest.skip("the goldens were written for other weights")
    data = PreparedDataset(data_root, "CHAOST2")
    fold = sslalpnet_folds(data.scan_ids(), CHAOST2)[0]
    volumes = data.volumes([*fold.queries, *fold.support])
    layouts = {}
    for class_id in expected["classes"]:
        plan = fold_plan("EP1", fold, class_id, volumes.stored, CHAOST2, classmap=data.classmap())
        layouts[class_id] = _layout(plan, class_id, CHAOST2, volumes, published=False, batch=16)
    return dict(expected=expected, layouts=layouts, volumes=volumes, model=load_model(fewshot_weights))


def test_support_keys_and_seeds(case):
    found = [[class_id, G.values_sha256([list(unit["key"][1]), unit["skey"][:16], adaptation_seed(unit["skey"])])]
             for class_id, layout in case["layouts"].items() for unit in layout.units]
    assert found == case["expected"]["units"]


def run(case, section: str, form: AdaptationForm):
    expected = case["expected"][section]
    previous = torch.get_num_threads()
    torch.set_num_threads(expected["environment"]["threads"])
    try:
        layout = case["layouts"][expected["class_id"]]
        unit = layout.units[expected["unit"]]
        slices, own = _episode_slices(layout, unit)
        model = case["model"]
        result = adapt(model, slices, own, form, seed=adaptation_seed(unit["skey"]))
        image, mask = layout.arrays[unit["key"]]
        batches = [b for b in layout.batches if b["key"] in unit["keys"]][:expected["batches"]]
        reads = {}
        for label, point in expected["points"].items():
            with adapted(model, result, ReadPoint(*point)):
                reads[label] = torch.from_numpy(np.concatenate(
                    [read_logits(model, image, mask, np.asarray(case["volumes"].images[b["scan"]])[b["zs"]])
                     for b in batches]))
    finally:
        torch.set_num_threads(previous)
    exact = G.same_environment(expected["environment"], expected["environment"]["threads"])
    assert G.values_sha256([result.pairs, result.pairs2]) == expected["pairs_sha256"]
    if exact:
        assert result.losses == expected["losses"] and result.norms == expected["norms"]
        assert G.state_sha256(result.weights()) == expected["read_weights_sha256"]
    else:
        np.testing.assert_allclose(result.losses, expected["losses"], rtol=1e-3, atol=1e-3)
        np.testing.assert_allclose(result.norms, expected["norms"], rtol=1e-2, atol=1e-3)
    for label, summary in expected["reads"].items():
        G.check(reads[label], summary, exact)


def test_short_adaptation(case):
    expected = case["expected"]["short"]
    form = AdaptationForm("tt", steps=expected["steps"], split=expected["split"],
                          read=ReadPoint(expected["steps"], "ema", 0.75))
    run(case, "short", form)


@pytest.mark.skipif(os.environ.get("VIMESANET_FULL") != "1", reason="set VIMESANET_FULL=1 for the 200-step check")
def test_full_adaptation(case):
    if "full" not in case["expected"]:
        pytest.skip("no full-adaptation golden")
    run(case, "full", FORMS["tt"])
