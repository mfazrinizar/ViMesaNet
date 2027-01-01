# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
from __future__ import annotations

import numpy as np
import pytest
from worlds import DEPTH, SCANS, SIZE, box_supervoxels

from vimesanet.data.episodes import (
    KINDS,
    EpisodeSettings,
    EpisodeStream,
    collate,
    runs_of,
    sampler_order,
)

TENSORS = ("support_img", "support_mask", "query_img", "query_mask")


def images(count: int = 5) -> dict[str, np.ndarray]:
    out = {}
    yy, xx = np.mgrid[:SIZE, :SIZE]
    for index, scan in enumerate(SCANS[:count]):
        rng = np.random.RandomState(index)
        out[scan] = np.stack([np.exp(-((yy - 30 - z) ** 2 + (xx - 34) ** 2) / 600.0) + 0.1 * rng.rand(SIZE, SIZE)
                              for z in range(DEPTH)]).astype(np.float32)
    return out


def stream(settings: EpisodeSettings | None = None, excluded=None, count: int = 5, n: int = 400) -> EpisodeStream:
    held = images(count)
    volumes = {scan: box_supervoxels() for scan in held}
    for scan, zs in (excluded or {}).items():
        volumes[scan][list(zs)] = 0
    return EpisodeStream(held, volumes, seed=7, n_episodes=n, modality="MR", settings=settings, excluded=excluded)


def test_sampler_order_is_the_set_difference_order():
    assert sampler_order(np.array([14, 15, 16, 17]), np.array([])) == list(set(np.array([14, 15, 16, 17])))
    assert sorted(sampler_order(np.arange(8), np.array([2, 3]))) == [0, 1, 4, 5, 6, 7]
    assert runs_of([3, 4, 5, 9, 1, 2]) == [[3, 4, 5], [1, 2]]


def test_an_episode_is_a_pure_function_of_its_index():
    s = stream()
    first = [s[i] for i in (5, 3, 5)]
    other = stream()[5]
    for key in TENSORS:
        assert np.array_equal(first[0][key], first[2][key]) and np.array_equal(first[0][key], other[key])
        assert first[0][key].shape == (1, SIZE, SIZE) and first[0][key].dtype == np.float32
    assert not np.array_equal(first[0]["query_img"], first[1]["query_img"])


def test_kinds_follow_the_coins():
    s = stream(n=2000)
    counts = s.kinds(2000)
    assert sum(counts.values()) == 2000
    shares = {k: v / 2000 for k, v in counts.items()}
    assert shares["absent"] == pytest.approx(0.3, abs=0.04)
    assert shares["cross"] == pytest.approx(0.35, abs=0.05)
    assert shares["span"] + shares["adjacent"] == pytest.approx(0.35, abs=0.05)


def test_absent_and_cross_episodes():
    s = stream()
    seen = set()
    for index in range(60):
        plan = s.plan(index)
        episode = s[index]
        seen.add(plan["kind"])
        if plan["kind"] == "absent":
            assert not episode["query_mask"].any() and plan["query"][2] is None
            scan, z, _ = plan["query"]
            assert s.scans[scan].counts[z, plan["support"][2]] == 0
        if plan["kind"] == "cross":
            assert plan["support"][0] != plan["query"][0]
        if plan["kind"] in ("span", "adjacent"):
            assert plan["support"][0] == plan["query"][0] and plan["support"][2] == plan["query"][2]
    assert seen == set(KINDS)


def test_setting2_never_draws_an_excluded_slice():
    excluded = {scan: [4, 5] for scan in SCANS[:5]}
    s = stream(excluded=excluded)
    for index in range(150):
        plan = s.plan(index)
        for _, z, _ in (plan["support"], plan["query"]):
            assert z not in (4, 5)


def test_strict_empty_band_keeps_the_episode_present():
    # at a distance of 0.1 the end band (gaps in (0.04, 0.1) of 9 slice spacings) is always empty
    far = stream(EpisodeSettings(absence_probability=1.0, absence_distance=0.1, cross_scan_share=0.0))
    present = stream(EpisodeSettings(absence_probability=1.0, absence_distance=0.1, cross_scan_share=0.0,
                                     empty_band="present"))
    kinds_far = [far.plan(i)["kind"] for i in range(100)]
    kinds_present = [present.plan(i)["kind"] for i in range(100)]
    assert kinds_far.count("absent") == 100 and kinds_present.count("absent") == 0


def test_collate_stacks_a_batch():
    s = stream()
    batch = collate([s[i] for i in range(3)])
    assert batch["support_img"].shape == (3, 1, SIZE, SIZE) and batch["index"].tolist() == [0, 1, 2]


def test_settings_are_checked():
    with pytest.raises(ValueError):
        EpisodeSettings(absence_probability=1.5)
    with pytest.raises(ValueError):
        EpisodeSettings(empty_band="never")
