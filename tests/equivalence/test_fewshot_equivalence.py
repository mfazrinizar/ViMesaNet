# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Released ViMesaNet-S-IC weights reproduce the reference outputs bit for bit: evaluation logits (one and three
support slices, scan and chunked execution) and one training forward/backward (logits, every gradient, the RNG state
after the stochastic-depth draws). Same thread count, ``requires_grad`` off for evaluation."""
from __future__ import annotations

import copy

import golden as G
import inputs
import pytest
import torch

from vimesanet.models import set_mesa_backend
from vimesanet.weights import load_model, read_metadata

pytestmark = pytest.mark.equivalence
EVALUATION_CASES = ("one_shot", "three_shot")


@pytest.fixture(scope="module")
def outputs(fewshot_weights) -> dict:
    model = load_model(fewshot_weights)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    cases = inputs.fewshot_cases()
    out = dict(source_state_sha256=read_metadata(fewshot_weights).get("source_state_sha256"))
    for name in EVALUATION_CASES:
        case = cases[name]
        out[name] = model.forward_cached_passes(model.encode_support(case["support"], case["mask"]), case["query"])
    chunked = copy.deepcopy(model)
    set_mesa_backend(chunked, "chunked", 64)
    case = cases["one_shot"]
    out["one_shot_chunked"] = chunked.forward_cached_passes(chunked.encode_support(case["support"], case["mask"]),
                                                            case["query"])
    model.train()
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    case = cases["train"]
    torch.manual_seed(inputs.TRAIN_SEED)
    passes = model.forward_passes(case["support"], case["mask"], case["query"])
    inputs.train_loss(passes, case["target"]).backward()
    out["train"] = [p.detach() for p in passes]
    out["train_grads"] = {n: p.grad for n, p in model.named_parameters() if p.grad is not None}
    out["train_rng"] = torch.get_rng_state()
    return out


def test_against_golden(outputs, golden):
    expected = golden["fewshot"]
    if outputs["source_state_sha256"] != expected["state_sha256"]:
        pytest.skip("the goldens were written for other weights")
    exact = G.same_environment(golden)
    for name in (*EVALUATION_CASES, "one_shot_chunked", "train"):
        for tensor, summary in zip(outputs[name], expected[name], strict=True):
            G.check(tensor, summary, exact)
    if exact:
        assert G.state_sha256(outputs["train_grads"]) == expected["train_grads_sha256"]
        assert G.tensor_sha256(outputs["train_rng"]) == expected["train_rng_sha256"]
