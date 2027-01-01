# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
from __future__ import annotations

import json

import numpy as np
import pytest

from vimesanet.data import CMR, PreparedDataset
from vimesanet.data import prepare as P


def test_centre_crop_pads_and_crops_around_the_centre():
    volume = np.arange(2 * 4 * 6, dtype=np.float64).reshape(2, 4, 6)
    out = P.centre_crop_slices(volume, (4, 4), padval=-1)
    assert out.shape == (2, 4, 4) and out.dtype == np.float64
    assert np.array_equal(out[0, :, :], volume[0, :, 1:5])
    padded = P.centre_crop_slices(volume, (6, 8), padval=-1)
    assert padded.shape == (2, 6, 8) and np.array_equal(padded[1, 1:5, 1:7], volume[1]) and padded[0, 0, 0] == -1


def test_chaos_label_values():
    stack = np.array([[0, 63, 126], [189, 252, 0]])
    assert np.array_equal(P.remap_chaos_labels(stack), [[0, 1, 2], [3, 4, 0]])
    with pytest.raises(ValueError):
        P.remap_chaos_labels(np.array([0, 63]))


def test_chaos_members_pair_and_sort():
    names = [f"Train_Sets/MR/2/T2SPIR/{kind}/IMG-0002-{i:05d}.{ext}" for kind, ext in (("DICOM_anon", "dcm"),
                                                                                       ("Ground", "png"))
             for i in (10, 2, 1)] + ["__MACOSX/Train_Sets/MR/2/T2SPIR/Ground/._IMG-0002-00001.png"]
    members = P.chaos_members(names)
    assert list(members) == ["2"] and [n[-9:] for n in members["2"]["dicom"]] == ["00001.dcm", "00002.dcm", "00010.dcm"]


def test_prepare_cmr_remaps_labels(tmp_path):
    sitk = pytest.importorskip("SimpleITK")
    source = tmp_path / "source"
    source.mkdir()
    for scan in range(1, CMR.scans + 1):
        image = sitk.GetImageFromArray(np.full((3, 8, 8), scan, dtype=np.int16))
        label = np.zeros((3, 8, 8), dtype=np.int16)
        label[1, 2:4, 2:4], label[1, 5, 5], label[2, 0, 0] = 200, 500, 600
        sitk.WriteImage(image, str(source / f"image_{scan}.nii.gz"))
        sitk.WriteImage(sitk.GetImageFromArray(label), str(source / f"label_{scan}.nii.gz"))
    manifest = P.prepare_cmr(source, tmp_path / "out")
    data = PreparedDataset(tmp_path / "out", "CMR")
    assert data.scan_ids() == [str(i) for i in range(1, 36)] and len(manifest["scans"]) == 35
    label = data.label("7")
    assert label[1, 2, 2] == 1 and label[1, 5, 5] == 2 and label[2, 0, 0] == 3 and label.dtype == np.uint8
    assert (tmp_path / "out" / CMR.folder / "image_7.nii.gz").read_bytes() == (source / "image_7.nii.gz").read_bytes()
    classmap = json.loads((tmp_path / "out" / CMR.folder / "classmap_1.json").read_text())
    assert classmap["LV-MYO"]["7"] == [1] and classmap["RV"]["7"] == [2]


def test_scoring_inputs_on_a_prepared_folder(tmp_path):
    sitk = pytest.importorskip("SimpleITK")
    from vimesanet.data import CHAOST2, SABS, normalize_volume
    from vimesanet.evaluation import scoring_inputs

    rng = np.random.default_rng(0)
    chaos_ids = [1, 2, 3, 5, 8, 10, 13, 15, 19, 20, 21, 22, 31, 32, 33, 34, 36, 37, 38, 39]
    for spec, ids, plane in ((CHAOST2, chaos_ids, 256), (SABS, list(range(30)), 257)):
        folder = tmp_path / spec.folder
        folder.mkdir(parents=True)
        for scan in ids:
            image = rng.uniform(0, 255, size=(3, plane, plane))
            sitk.WriteImage(sitk.GetImageFromArray(image), str(folder / f"image_{scan}.nii.gz"))
            label = sitk.GetImageFromArray(np.zeros((3, plane, plane), np.uint8))
            sitk.WriteImage(label, str(folder / f"label_{scan}.nii.gz"))
        data = PreparedDataset(tmp_path, spec)
        fold, volumes = scoring_inputs(data, "EP1-ADNet", 0)
        assert set(volumes.images) == {*fold.queries, *fold.support} and fold.support == ((str(ids[2]),))
        scan = fold.queries[0]
        if spec.modality == "MR":
            assert volumes.ct_stats is None
            assert np.array_equal(volumes.images[scan], normalize_volume(data.image(scan), "MR"))
        else:
            assert volumes.ct_stats == data.ct_statistics(scoring_inputs(data, "EP1", 0)[0].train)
            assert volumes.images[scan].shape == (3, 256, 256) and volumes.stored[scan].shape == (3, 257, 257)
            _, cross = scoring_inputs(data, "EP1-ADNet", 0, cross_domain=True)
            assert cross.ct_stats is None
            assert np.array_equal(cross.images[scan], normalize_volume(data.image(scan), "MR"))
