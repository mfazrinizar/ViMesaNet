# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
from __future__ import annotations

import hashlib

import numpy as np
import pytest
import torch

from vimesanet.adaptation import (
    FORMS,
    AdaptationForm,
    ReadPoint,
    adapt,
    adaptation_seed,
    adapted,
    form,
    restore,
    support_key,
)
from vimesanet.adaptation import episodes as E
from vimesanet.adaptation import seeds as S
from vimesanet.models import build_model

TINY = dict(channels=(8, 16, 24, 32), depths=(1, 2, 3, 2), heads=2, head_dim=4, value_dims=(4, 8, 8))
NEW = ("reads.", "decoder.", "backbone.stem.stride1.")


def tiny_ic(seed: int = 0):
    torch.manual_seed(seed)
    backbone = dict(TINY, in_channels=1, stride1_channels=8, drop_path_rate=0.1, output_stride=16)
    return build_model("vimesanet_s_ic", backbone=backbone, train_size=64, decoder_dim=16, head_widths=(8, 8),
                       read_value_dim=8, label_dim=4).eval()


def disc(size: int, centre: tuple[int, int], radius: float) -> np.ndarray:
    rows, cols = np.mgrid[:size, :size]
    return (((rows - centre[0]) ** 2 + (cols - centre[1]) ** 2) <= radius ** 2).astype(np.float32)


def support_slices(size: int = 64):
    rng = np.random.default_rng(0)
    out = []
    for centre, radius in (((28, 30), 9), ((32, 34), 12), ((36, 30), 7)):
        mask = disc(size, centre, radius)
        image = (rng.standard_normal((size, size)) * 0.3 + 1.5 * mask).astype(np.float32)
        out.append((image, mask))
    return out


def short(name: str, steps: int = 3, split: int = 2) -> AdaptationForm:
    base = FORMS[name]
    return AdaptationForm(name, steps=steps, view=base.view, split=split, read=ReadPoint(steps, "ema", 0.75))


def test_seeds():
    image, mask = np.ones((1, 4, 4), np.float32), np.zeros((1, 4, 4), np.float32)
    digest = hashlib.sha256()
    for array in (image, mask):
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    key = support_key(image, mask)
    assert key == digest.hexdigest()
    seed = adaptation_seed(key)
    assert seed == int(hashlib.sha256(f"{key}|{S.SEED_TAG}".encode()).hexdigest()[:8], 16)
    assert adaptation_seed(key, 1) == int(hashlib.sha256(f"{key}|{S.SEED_TAG}|draw1".encode()).hexdigest()[:8], 16)
    assert S.second_seed(seed) != seed and 0 <= S.drop_seed(S.second_seed(seed), 5) < 2 ** 32
    with pytest.raises(ValueError):
        adaptation_seed(key, -1)


def test_forms_registry():
    assert set(FORMS) == {"zero", "tt", "vt", "ts15", "ts30", "vs15"}
    assert form("tt").read.name == "s200anc75e" and form("tt").steps == 200 and form("tt").split == 100
    assert not form("zero").adapts and form("vt").view.kind == "size" and form("ts30").view.shift == 0.30
    with pytest.raises(ValueError):
        form("other")


def test_views():
    image, mask = support_slices()[1]
    out = E.signal_view(image, mask, 2.0)
    inside, outside = mask > 0.5, disc(64, (32, 34), 18) < 0.5
    assert out.dtype == np.float32 and np.array_equal(out[outside], image[outside])
    assert (out[inside] >= image[inside]).all() and np.array_equal(E.signal_view(image, mask, 1.0), image)
    warped, warped_mask, s = E.size_view(image, mask, 0.0)
    assert s == 0.5 and 0 < warped_mask.sum() < mask.sum()
    shifted = E.shift_view(image, mask, axis=0, q=0.5)
    assert shifted is not None and 0 < shifted[1].sum() < mask.sum() and shifted[1][-1].any()
    assert E.shift_view(image, mask, axis=1, q=1.2)[1].sum() == 0
    assert E.shift_view(image, np.zeros_like(mask), 0, 0.5) is None
    assert E.log_uniform(0.0, 0.5, 2.0) == 0.5 and abs(E.log_uniform(0.5, 0.5, 2.0) - 1.0) < 1e-12


def test_episodes_are_functions_of_seed_and_step():
    slices = support_slices()
    settings = E.EpisodeSettings()
    a = E.cross_episode(slices, 1, 99, 3, settings)
    b = E.cross_episode(slices, 1, 99, 3, settings)
    for key in ("support_img", "support_mask", "query_img", "query_mask"):
        assert np.array_equal(a[key], b[key]) and a[key].shape == (1, 64, 64) and a[key].dtype == np.float32
    assert a["pair"][0] == 1 and a["pair"] == b["pair"]
    second = E.second_episode(slices, 1, E.View("shift", 1.0, "signal"), S.second_seed(99), 3, settings)
    assert second["pair"][0] == 1 and second["query_mask"].shape == (1, 64, 64)


def test_adaptation_changes_only_the_new_parts_and_restores():
    model = tiny_ic()
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    result = adapt(model, support_slices(), 1, short("tt"), seed=1234)
    assert len(result.losses) == 3 and len(result.norms) == 3 and result.nonfinite is None
    assert sorted(result.states) == [2, 3] and result.seed2 == S.second_seed(1234)
    for name, p in model.named_parameters():
        changed = not torch.equal(p, before[name])
        assert not changed or name.startswith(NEW), name
    assert any(not torch.equal(dict(model.named_parameters())[n], before[n]) for n in result.names)
    weights = result.weights()
    for n in result.names:
        expected = before[n] + 0.75 * (result.states[3]["ema"][n] - before[n])
        assert torch.equal(weights[n], expected)
    restore(model, result)
    assert all(torch.equal(p, before[n]) for n, p in model.named_parameters())
    assert not model.training and not any(p.requires_grad for p in model.parameters())


def test_adaptation_is_reproducible_and_salts_differ():
    first = adapt(tiny_ic(), support_slices(), 0, short("vt"), seed=7)
    second = adapt(tiny_ic(), support_slices(), 0, short("vt"), seed=7)
    other = adapt(tiny_ic(), support_slices(), 0, short("vt"), seed=8)
    assert first.losses == second.losses and first.norms == second.norms
    assert all(torch.equal(first.states[3]["ema"][n], second.states[3]["ema"][n]) for n in first.names)
    assert first.losses != other.losses


def test_forms_share_episode_one():
    tt = adapt(tiny_ic(), support_slices(), 2, short("tt"), seed=5)
    ts = adapt(tiny_ic(), support_slices(), 2, short("ts30"), seed=5)
    assert tt.pairs == ts.pairs and tt.pairs2 == ts.pairs2


def test_zero_form_and_context():
    model = tiny_ic()
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    result = adapt(model, support_slices(), 0, "zero", seed=1)
    assert result.losses == [] and all(torch.equal(p, before[n]) for n, p in model.named_parameters())
    trained = adapt(model, support_slices(), 0, short("tt"), seed=3)
    with adapted(model, trained, ReadPoint(2, "last", 1.0)):
        params = dict(model.named_parameters())
        assert all(torch.equal(params[n], trained.states[2]["last"][n]) for n in trained.names)
    assert all(torch.equal(p, before[n]) for n, p in model.named_parameters())


def test_nonfinite_step_reads_the_trained_weights():
    slices = support_slices()
    broken = [(np.full_like(slices[0][0], np.nan), slices[0][1])] + slices[1:]
    model = tiny_ic()
    with pytest.raises(FloatingPointError):
        adapt(model, broken, 0, short("tt"), seed=1)
    restore_model = tiny_ic()
    result = adapt(restore_model, slices, 0, short("tt"), seed=1)
    result.nonfinite, result.states = dict(step=0, what="loss"), {}
    assert all(torch.equal(w, result.kept[n]) for n, w in result.weights().items())
