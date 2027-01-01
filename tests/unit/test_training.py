# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch
from worlds import TINY, make_dataset, make_supervoxels

from vimesanet.models import build_model
from vimesanet.training import EMA, TrainConfig, ema_decay, lr_factor, parameter_groups, train, training_step
from vimesanet.training.checkpoint import load_checkpoint, save_checkpoint
from vimesanet.training.optim import build_optimizer, default_warmup, set_learning_rates
from vimesanet.weights import load_model, state_sha256


def tiny(seed: int = 0):
    torch.manual_seed(seed)
    return build_model("vimesanet_s_ic", **TINY)


def batch(size: int = 2, side: int = 64, seed: int = 0) -> dict:
    g = torch.Generator().manual_seed(seed)
    mask = torch.zeros(size, 1, side, side)
    mask[:, :, 20:40, 16:36] = 1.0
    target = torch.zeros(size, 1, side, side)
    target[:, :, 22:44, 18:34] = 1.0
    return dict(support_img=torch.randn(size, 1, side, side, generator=g), support_mask=mask,
                query_img=torch.randn(size, 1, side, side, generator=g), query_mask=target)


def test_schedule_warms_up_then_decays_to_zero():
    assert default_warmup(12500) == 625 and default_warmup(3000) == 150 and default_warmup(10) == 1
    assert lr_factor(0, 100, 5) == pytest.approx(0.2 * 0.5 * (1 + math.cos(0.0)))
    assert lr_factor(4, 100, 5) == pytest.approx(0.5 * (1 + math.cos(math.pi * 0.04)))
    assert lr_factor(100, 100, 5) == pytest.approx(0.0, abs=1e-12)


def test_parameter_groups_split_new_parts_and_trunk():
    model = tiny()
    new, trunk = parameter_groups(model, 6e-4, 0.1)
    names = {id(p): n for n, p in model.named_parameters()}
    assert all(names[id(p)].startswith(("reads.", "decoder.", "backbone.stem.stride1.")) for p in new["params"])
    assert all(names[id(p)].startswith("backbone.") for p in trunk["params"])
    assert len(new["params"]) + len(trunk["params"]) == len(list(model.parameters()))
    assert trunk["lr"] == 0.1 * 6e-4
    assert len(parameter_groups(model, 6e-4, 1.0)) == 1
    optimizer = build_optimizer(model, lr=6e-4, shell_lr_multiplier=0.1)
    assert set_learning_rates(optimizer, 0, 10, 2) == 6e-4 * lr_factor(0, 10, 2)
    assert optimizer.param_groups[1]["lr"] == 0.1 * 6e-4 * lr_factor(0, 10, 2)


def test_ema_warm_up_and_cap():
    assert ema_decay(0) == pytest.approx(0.1)
    assert ema_decay(8989) < 0.999 and ema_decay(8990) == 0.999
    assert ema_decay(4499) == pytest.approx(4500 / 4509) and ema_decay(2999) == pytest.approx(3000 / 3009)


def test_ema_update_follows_the_rule():
    model = torch.nn.Linear(3, 2)
    ema = EMA(model, 0.999)
    start = {k: v.clone() for k, v in ema.state_dict().items()}
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    ema.update(model)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(ema.state_dict()[name], 0.1 * start[name] + 0.9 * value)
    assert ema.updates == 1


def test_microbatches_accumulate_the_batch_gradient():
    data = batch(4)
    results = []
    for micro in (None, 2):
        model = tiny()
        optimizer = build_optimizer(model, lr=1e-3)
        torch.manual_seed(5)
        model.eval()
        out = training_step(model, optimizer, data, microbatch=micro)
        results.append((out, {n: p.detach().clone() for n, p in model.named_parameters()}))
    torch.testing.assert_close(results[0][0]["loss"], results[1][0]["loss"], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(results[0][0]["norm"], results[1][0]["norm"], rtol=1e-4, atol=1e-6)
    for name, value in results[0][1].items():
        torch.testing.assert_close(value, results[1][1][name], rtol=1e-4, atol=1e-6)


def test_a_non_finite_step_stops_before_the_update():
    model = tiny()
    optimizer = build_optimizer(model, lr=1e-3)
    before = state_sha256(model.state_dict())
    data = batch(1)
    data["query_img"][0, 0, 0, 0] = float("nan")
    with pytest.raises(FloatingPointError):
        training_step(model, optimizer, data)
    assert state_sha256(model.state_dict()) == before


def test_checkpoint_restores_the_run(tmp_path):
    model = tiny()
    optimizer = build_optimizer(model, lr=1e-3, shell_lr_multiplier=0.1)
    ema = EMA(model)
    model.train()
    training_step(model, optimizer, batch())
    ema.update(model)
    save_checkpoint(tmp_path / "c.safetensors", model, optimizer, ema, dict(step=1, log=[]), torch.device("cpu"))
    rng = torch.get_rng_state()
    other = tiny(seed=3)
    other_optimizer = build_optimizer(other, lr=1e-3, shell_lr_multiplier=0.1)
    other_ema = EMA(other)
    torch.manual_seed(99)
    state = load_checkpoint(tmp_path / "c.safetensors", other, other_optimizer, other_ema, torch.device("cpu"))
    assert state["step"] == 1 and other_ema.updates == 1 and torch.equal(torch.get_rng_state(), rng)
    assert state_sha256(other.state_dict()) == state_sha256(model.state_dict())
    assert state_sha256(other_ema.state_dict()) == state_sha256(ema.state_dict())
    for mine, theirs in zip(optimizer.param_groups, other_optimizer.param_groups, strict=True):
        for p, q in zip(mine["params"], theirs["params"], strict=True):
            for key, value in optimizer.state.get(p, {}).items():
                assert torch.equal(value, other_optimizer.state[q][key])


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = make_dataset(tmp_path_factory.mktemp("prepared"))
    return root, make_supervoxels(root / "supervoxels.npz")


def config(world, out, **overrides) -> TrainConfig:
    root, supervoxels = world
    values = dict(dataset="CHAOST2", data_root=str(root), supervoxels=str(supervoxels), fold=0, seed=11,
                  out=str(out), steps=4, batch=2, shell_lr_multiplier=1.0, model_overrides=TINY, size=64,
                  commit_every=2, log_every=1, device="cpu")
    values.update(overrides)
    return TrainConfig(**values)


def test_a_stopped_run_resumes_bit_for_bit(world, tmp_path):
    whole = train(config(world, tmp_path / "whole"), log=None)
    assert whole["status"] == "completed" and whole["ema_updates"] == 4 and len(whole["log"]) == 4
    paused = train(config(world, tmp_path / "parts", stop_after=2), log=None)
    assert paused["status"] == "paused" and (tmp_path / "parts/checkpoint.safetensors").is_file()
    resumed = train(config(world, tmp_path / "parts"), log=None)
    for key in ("final_state_sha256", "final_ema_state_sha256", "final_rng_sha256"):
        assert resumed[key] == whole[key], key
    assert [row["loss"] for row in resumed["log"]] == [row["loss"] for row in whole["log"]]
    assert not (tmp_path / "parts/checkpoint.safetensors").exists()
    model = load_model(tmp_path / "whole/final_ema.safetensors")
    assert state_sha256(model.state_dict()) == whole["final_ema_state_sha256"]
    assert json.loads((tmp_path / "whole/run.json").read_text())["status"] == "completed"
    assert train(config(world, tmp_path / "whole"), log=None)["status"] == "completed"


def test_a_checkpoint_of_another_run_is_refused(world, tmp_path):
    train(config(world, tmp_path / "run", steps=2, stop_after=1), log=None)
    with pytest.raises(ValueError, match="another run"):
        train(config(world, tmp_path / "run", steps=2, lr=1e-3), log=None)


def test_setting2_runs_and_strict_needs_clean_supervoxels(world, tmp_path):
    root, _ = world
    lenient = train(config(world, tmp_path / "lenient", setting="lenient", steps=2), log=None)
    assert lenient["data"]["excluded"] == 2 * 15
    with pytest.raises(ValueError, match="admissible"):
        train(config(world, tmp_path / "strict", setting="strict", group="lower", steps=2), log=None)
    clean = make_supervoxels(tmp_path / "clean.npz", excluded={s: [4, 5] for s in map(str, range(1, 21))})
    strict = train(config(world, tmp_path / "strict2", setting="strict", group="lower", steps=2,
                          supervoxels=str(clean)), log=None)
    assert strict["status"] == "completed" and strict["data"]["excluded"] == 2 * 15


def test_config_checks():
    with pytest.raises(ValueError):
        TrainConfig(dataset="CHAOST2", data_root=".", supervoxels=".", fold=0, seed=0, out=".", setting="strict")
    with pytest.raises(ValueError):
        TrainConfig(dataset="CHAOST2", data_root=".", supervoxels=".", fold=0, seed=0, out=".", microbatch=3,
                    shell_lr_multiplier=1.0)
    with pytest.raises(ValueError):
        TrainConfig(dataset="CHAOST2", data_root=".", supervoxels=".", fold=0, seed=0, out=".")
    cfg = TrainConfig(dataset="CHAOST2", data_root=".", supervoxels=".", fold=0, seed=0, out=".", init="w",
                      setting="strict", group="upper", steps=3000)
    assert cfg.warmup == 150 and cfg.episode_settings().empty_band == "present"
    assert TrainConfig.from_dict(cfg.to_dict()).to_dict() == cfg.to_dict()
    assert np.isclose(cfg.lr * cfg.shell_lr_multiplier, 6e-5)
