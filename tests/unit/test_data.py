# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
from __future__ import annotations

import math

import numpy as np
import pytest

from vimesanet.data import (
    CHAOST2,
    CMR,
    SABS,
    admissible_slices,
    adnet_folds,
    ct_statistics,
    leakage,
    normalize_volume,
    pinned_sum,
    scored_classes,
    sslalpnet_folds,
    training_folds,
    zscore,
)
from vimesanet.data import augment as A
from vimesanet.data import gin_ipa as G
from vimesanet.data.normalize import _pairwise

CHAOS_IDS = ["1", "2", "3", "5", "8", "10", "13", "15", "19", "20", "21", "22", "31", "32", "33", "34", "36", "37",
             "38", "39"]


@pytest.mark.parametrize("n", [1, 7, 8, 9, 127, 128, 129, 1000, 8191, 8192, 8193, 3 * 8192 + 5, 70001])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_pinned_sum_is_blockwise_pairwise(n, dtype):
    rng = np.random.default_rng(n)
    a = (rng.standard_normal(n) * 5 + 2).astype(dtype)
    expected = dtype(0)
    for start in range(0, n, 8192):
        expected = dtype(expected + _pairwise(a[start:start + 8192]))
    got = pinned_sum(a)
    assert got.dtype == dtype and got == expected
    assert math.isclose(float(got), math.fsum(a.astype(np.float64)), rel_tol=1e-4, abs_tol=1e-3)
    assert pinned_sum(a.reshape(1, -1)) == got


def test_zscore_and_normalisation():
    rng = np.random.default_rng(0)
    volume = rng.uniform(0, 500, size=(5, 260, 257)).astype(np.float64)
    z = zscore(volume)
    assert z.dtype == np.float32 and z.shape == volume.shape
    assert abs(float(z.astype(np.float64).mean())) < 1e-5 and abs(float(z.astype(np.float64).std()) - 1) < 1e-5
    reference = (volume - volume.mean()) / volume.std()
    assert np.abs(z - reference).max() < 1e-5
    mr = normalize_volume(volume, "MR")
    assert mr.shape == (5, 256, 256) and np.array_equal(mr, z[:, :256, :256])
    ct = normalize_volume(volume, "CT", (100.0, 50.0))
    assert ct.dtype == np.float32 and np.array_equal(ct, ((np.float32(volume) - 100.0) / 50.0)[:, :256, :256])
    assert np.array_equal(normalize_volume(volume, "CT", None), mr)
    with pytest.raises(ValueError):
        normalize_volume(volume, "US")


def test_ct_statistics():
    rng = np.random.default_rng(1)
    volumes = [rng.uniform(0, 255, size=(n, 9, 11)) for n in (3, 4, 5)]
    mean, std = ct_statistics(volumes)
    joined = np.concatenate([v.ravel() for v in volumes])
    assert math.isclose(mean, joined.mean(), rel_tol=1e-12) and math.isclose(std, joined.std(), rel_tol=1e-12)
    loaded = ct_statistics(load=lambda s: volumes[int(s)], scans=["0", "1", "2"])
    assert loaded == (mean, std)


def test_sslalpnet_folds():
    folds = sslalpnet_folds(CHAOS_IDS, CHAOST2)
    assert folds[0].queries == ("1", "2", "3", "5") and folds[0].support == ("8",) and len(folds[0].train) == 15
    assert folds[4].queries == ("36", "37", "38", "39") and folds[4].support == ("1",)
    sabs = sslalpnet_folds(range(30), SABS)
    assert [f.support for f in sabs] == [("6",), ("12",), ("18",), ("24",), ("0",)]
    assert all(len(f.train) == 23 and len(f.queries) == 6 for f in sabs)
    with pytest.raises(ValueError):
        sslalpnet_folds(CHAOS_IDS[:-1], CHAOST2)


def test_adnet_folds_hold_out_the_training_folds_blocks():
    for spec, ids in ((CHAOST2, CHAOS_IDS), (SABS, [str(i) for i in range(30)])):
        published, trained = adnet_folds(ids, spec), sslalpnet_folds(ids, spec)
        for p, t in zip(published, trained, strict=True):
            assert leakage(p, t) == []
    folds = adnet_folds(CHAOS_IDS, CHAOST2)
    assert folds[0].support == ("3",) and folds[0].queries == ("1", "2", "5", "8")
    assert folds[4].support == ("37",) and folds[4].queries == ("1", "36", "38", "39")
    cmr = training_folds([str(i) for i in range(1, 36)], CMR)
    ids = sorted((str(i) for i in range(1, 36)), key=int)
    assert [ids.index(f.support[0]) for f in cmr] == [2, 9, 16, 23, 29]
    assert all(len(f.train) == 27 for f in cmr)


def test_settings():
    assert scored_classes(CHAOST2, "s1") == (1, 2, 3, 4)
    assert scored_classes(SABS, "strict", "upper") == (6, 1)
    assert scored_classes(SABS, "lenient") == (6, 2, 3, 1)
    with pytest.raises(ValueError):
        scored_classes(CMR, "lenient")
    names = CHAOST2.label_names
    classmap = {name: {"a": []} for name in names}
    classmap["LIVER"]["a"], classmap["SPLEEN"]["a"] = [1, 2, 3], [3, 4]
    classmap["RK"]["a"], classmap["LK"]["a"] = [2, 3], [3]
    depth = {"a": 6}
    assert admissible_slices(classmap, CHAOST2, "s1", depth) == {"a": [0, 1, 2, 3, 4, 5]}
    assert admissible_slices(classmap, CHAOST2, "strict", depth, group="upper") == {"a": [0, 5]}
    assert admissible_slices(classmap, CHAOST2, "strict", depth, group="lower") == {"a": [0, 1, 4, 5]}
    assert admissible_slices(classmap, CHAOST2, "lenient", depth) == {"a": [0, 1, 2, 4, 5]}


def test_warp_matches_identity_and_shift():
    rng = np.random.default_rng(0)
    image = rng.standard_normal((20, 24, 2)).astype(np.float32)
    identity = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float64)
    assert np.array_equal(A.warp_affine_bilinear(image, identity), image)
    shifted = A.warp_affine_bilinear(image, np.array([[1, 0, 3], [0, 1, 0]], dtype=np.float64))
    assert np.array_equal(shifted[:, 3:], image[:, :-3]) and not shifted[:, :3].any()
    kernel = A.gaussian_kernel(21, 5)
    assert math.isclose(kernel.sum(), 1.0, rel_tol=1e-12) and np.array_equal(kernel, kernel[::-1])


def test_augmentation_is_a_function_of_the_generator():
    rng = np.random.default_rng(3)
    image = rng.standard_normal((64, 64)).astype(np.float32)
    mask = np.zeros((64, 64), dtype=np.float32)
    mask[20:40, 22:44] = 1
    a = A.augment_pair(image, mask, np.random.RandomState([1, 3, 0]))
    b = A.augment_pair(image, mask, np.random.RandomState([1, 3, 0]))
    c = A.augment_pair(image, mask, np.random.RandomState([1, 3, 1]))
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    assert not np.array_equal(a[0], c[0])
    assert a[0].shape == (1, 64, 64) and a[0].dtype == np.float32
    assert set(np.unique(a[1])) <= {0.0, 1.0} and 0.5 < a[1].sum() / mask.sum() < 2.0


def test_gin_ipa_views():
    rng = np.random.default_rng(4)
    episode = dict(support_img=rng.standard_normal((1, 64, 64)).astype(np.float32),
                   query_img=rng.standard_normal((1, 64, 64)).astype(np.float32), support_mask=np.zeros((1, 64, 64)))
    settings = G.GinIpaSettings()
    one = G.episode_views(episode, np.random.RandomState([2, 5, 0]), settings)
    two = G.episode_views(episode, np.random.RandomState([2, 5, 0]), settings)
    for side in G.SIDES:
        view = one[f"{side}_img"]
        assert view.dtype == np.float32 and view.shape == (1, 64, 64) and np.isfinite(view).all()
        assert np.array_equal(view, two[f"{side}_img"])
        norm_in, norm_out = np.linalg.norm(episode[f"{side}_img"]), np.linalg.norm(view)
        assert 0.2 < norm_out / norm_in < 1.5
    assert one["support_mask"] is episode["support_mask"]
    keep = G.coins(np.random.RandomState([2, 6, 0]), 0.5)
    chosen = G.with_views(episode, one, [False, True])
    assert chosen["support_img"] is episode["support_img"] and chosen["query_img"] is one["query_img"]
    assert len(keep) == 2
