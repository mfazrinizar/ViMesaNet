# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
from __future__ import annotations

import numpy as np
import pytest
from worlds import write_nifti

from vimesanet.data import supervoxels as S
from vimesanet.data.cross_scan import cross_scan_pairs, mapped_height
from vimesanet.data.episodes import ScanSupervoxels


def blocks_volume(depth: int = 6, size: int = 24) -> np.ndarray:
    """Two constant halves (left 10, right 200) with a bright square: three flat regions."""
    image = np.full((depth, size, size), 10.0)
    image[:, :, size // 2:] = 200.0
    image[:, 4:10, 4:10] = 120.0
    return image


def test_felzenszwalb_labels_flat_regions_by_their_first_voxel():
    labels = S.felzenszwalb_3d(blocks_volume(), scale=1, sigma=0, min_size=1)
    assert labels.dtype == np.int64 and labels.shape == (6, 24, 24)
    assert len(np.unique(labels)) == 3
    assert labels[0, 0, 0] == 0 and labels[0, 0, 12] == 1 and labels[0, 4, 4] == 2


def test_felzenszwalb_minimum_size_merges_small_segments():
    image = blocks_volume()
    image[:, 4:10, 4:10] = 10.0
    image[0, 20, 2] = 11.0
    small = S.felzenszwalb_3d(image, scale=1, sigma=0, min_size=1)
    merged = S.felzenszwalb_3d(image, scale=1, sigma=0, min_size=50)
    assert len(np.unique(small)) == 3 and len(np.unique(merged)) == 2


def test_supervoxels_are_int32_and_zero_outside_the_body():
    image = blocks_volume()
    image[:, :, :3] = 0.0
    out = S.supervoxels_of(image, (7.7, 1.25, 1.25), min_size=10)
    assert out.dtype == np.int32
    assert (out[:, :, :3] == 0).all() and (out[:, :, 3:] > 0).all()


def test_body_mask_keeps_the_largest_component_with_holes_filled():
    image = np.zeros((20, 20))
    image[2:12, 2:12] = 50.0
    image[5:7, 5:7] = 0.0
    image[15:17, 15:17] = 50.0
    mask = S.body_mask(image)
    assert mask[6, 6] and not mask[16, 16] and mask.sum() == 100
    assert not S.body_mask(np.zeros((4, 4))).any()


def test_blocks_and_budgets():
    assert S.blocks_of(10, [3, 4, 8]) == [(0, 3), (5, 8), (9, 10)]
    assert S.blocks_of(4, []) == [(0, 4)]
    l0, l_star = S.STRICT_RULES[("CHAOST2", "lower")]
    assert [S.block_budget(n, 5000, l_star, l0) for n in (1, 2, 3, 5, 6, 7, 9, 10, 30)] == \
        [625, 1250, 1875, 3125, 3750, 4375, 5000, 5000, 5000]
    with pytest.raises(ValueError):
        S.block_budget(3, 5000, None, 10)
    with pytest.raises(ValueError):
        S.blocks_of(5, [5])


def test_clean_supervoxels_read_only_admissible_slices():
    image = blocks_volume(depth=8)
    whole = S.supervoxels_of(image, (7.7, 1.25, 1.25), min_size=10)
    same, record = S.clean_supervoxels(image, (7.7, 1.25, 1.25), [], min_size=10)
    assert np.array_equal(same, whole) and record["blocks"] == [[0, 8]]
    changed = image.copy()
    changed[3] = 1000.0 * np.random.RandomState(0).rand(*image.shape[1:])
    clean, record = S.clean_supervoxels(changed, (7.7, 1.25, 1.25), [3], min_size=10)
    reference, _ = S.clean_supervoxels(image, (7.7, 1.25, 1.25), [3], min_size=10)
    assert np.array_equal(clean, reference) and (clean[3] == 0).all()
    assert record["blocks"] == [[0, 3], [4, 8]] and record["offsets"][0] == 0
    assert set(np.unique(clean[:3])).isdisjoint(set(np.unique(clean[4:])) - {0})


def test_artefact_round_trip_and_checks(tmp_path):
    volumes = {"2": np.arange(24, dtype=np.int32).reshape(2, 3, 4), "10": np.ones((1, 2, 2), dtype=np.int32)}
    manifest = S.save_supervoxels(tmp_path / "sv.npz", volumes, dict(dataset="X"))
    assert manifest["data_sha256"] == S.data_sha256({k: S.array_sha256(v) for k, v in volumes.items()})
    loaded, read = S.load_supervoxels(tmp_path / "sv.npz", scans=["10"])
    assert list(loaded) == ["10"] and np.array_equal(loaded["10"], volumes["10"]) and read["dataset"] == "X"
    with pytest.raises(ValueError):
        S.load_supervoxels(tmp_path / "sv.npz", sha256="0" * 64)
    with pytest.raises(ValueError):
        S.load_supervoxels(tmp_path / "sv.npz", scans=["3"])


def test_read_nifti_gives_the_stored_array_and_itk_spacing(tmp_path):
    volume = np.random.RandomState(0).rand(3, 5, 4)
    write_nifti(tmp_path / "v.nii.gz", volume, spacing=(1.25, 1.5, 7.7))
    read, spacing = S.read_nifti(tmp_path / "v.nii.gz")
    assert read.dtype == np.float64 and np.array_equal(read, volume)
    assert spacing == (7.7, 1.25, 1.5)


def scan_pair(depth=12, size=64):
    rng = np.random.RandomState(1)
    yy, xx = np.mgrid[:size, :size]
    image = np.stack([100 * np.exp(-((yy - 32) ** 2 + (xx - 32) ** 2) / (200.0 + 20 * z)) for z in range(depth)])
    image = image + rng.rand(depth, size, size)
    volume = np.zeros((depth, size, size), dtype=np.int32)
    volume[:, :32, :] = 1
    volume[:, 32:, :] = 2
    volume[: depth // 2] += 2
    volume[:, :, :4] = 0
    return image.astype(np.float32), volume


def test_cross_scan_pairs_match_a_scan_with_its_copy():
    image, volume = scan_pair()
    scans = {s: ScanSupervoxels(s, volume, 200) for s in ("1", "2")}
    drawable = {s: scans[s].drawable(200) for s in scans}
    pairs = cross_scan_pairs({"1": image, "2": image}, {"1": volume, "2": volume}, "MR", drawable)
    assert {(p["s"], p["t"]) for p in pairs} == {(1, 1), (2, 2), (3, 3), (4, 4)}
    assert all(p["scale"] == 1.0 and p["shift"] == 0.0 and p["iou"] == 1.0 for p in pairs)
    admissible = {s: range(volume.shape[0]) for s in scans}
    assert cross_scan_pairs({"1": image, "2": image}, {"1": volume, "2": volume}, "MR", drawable,
                            admissible=admissible) == pairs


def test_mapped_height_round_trip():
    forward = mapped_height(7, 30, 40, 1.1, 0.05, forward=True)
    back = mapped_height(forward, 40, 30, 1.1, 0.05, forward=False)
    assert back == pytest.approx(7.0)


def test_strict_cross_scan_pairs_never_read_an_excluded_slice():
    image, volume = scan_pair()
    excluded = [5, 6]
    admissible = {s: [z for z in range(volume.shape[0]) if z not in excluded] for s in ("1", "2")}
    scans = {s: ScanSupervoxels(s, volume, 200, excluded) for s in ("1", "2")}
    drawable = {s: scans[s].drawable(200) for s in scans}
    changed = image.copy()
    changed[excluded] = 1000.0 * np.random.RandomState(2).rand(len(excluded), *image.shape[1:])
    other = volume.copy()
    other[excluded] = 7
    first = cross_scan_pairs({"1": image, "2": image}, {"1": volume, "2": volume}, "MR", drawable,
                             admissible=admissible)
    second = cross_scan_pairs({"1": changed, "2": image}, {"1": other, "2": volume}, "MR", drawable,
                              admissible=admissible)
    assert first == second and first
