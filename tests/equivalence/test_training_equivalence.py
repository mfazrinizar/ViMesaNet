# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""The training path reproduces the reference on CHAOST2 (fold 0, seed 2104), by content hashes:

- the supervoxels of one scan, full volume and strict lower group (and, with ``VIMESANET_FULL=1``, every scan of the
  three artefacts, whose data hashes include ADNet's released supervoxels);
- with the supervoxel artefacts (``VIMESANET_SUPERVOXELS_DIR``: ``supervoxels_chaost2.npz``,
  ``supervoxels_chaost2_strict_lower.npz``, ``supervoxels_chaost2_strict_upper.npz``, as generated from the prepared
  data): the cross-scan pairs, the first 64 episodes of Setting 1, lenient and strict (both groups) runs, and with the
  ImageNet weights one training step (batch 1) bitwise in the goldens' environment.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import golden as G
import numpy as np
import pytest
import torch

from vimesanet.data import CHAOST2, PreparedDataset, admissible_slices
from vimesanet.data import supervoxels as S
from vimesanet.data.cross_scan import cross_scan_pairs
from vimesanet.data.episodes import KINDS, ScanSupervoxels
from vimesanet.training import TrainConfig, train
from vimesanet.training.trainer import build_stream, load_training_data

pytestmark = pytest.mark.equivalence
ARTEFACTS = {"full": "supervoxels_chaost2.npz", "strict_lower": "supervoxels_chaost2_strict_lower.npz",
             "strict_upper": "supervoxels_chaost2_strict_upper.npz"}
CELLS = {"s1": dict(setting="s1", artefact="full"), "lenient": dict(setting="lenient", artefact="full"),
         "strict_lower": dict(setting="strict", group="lower", artefact="strict_lower"),
         "strict_upper": dict(setting="strict", group="upper", artefact="strict_upper")}
TENSORS = ("support_img", "support_mask", "query_img", "query_mask")


@pytest.fixture(scope="module")
def expected(golden):
    if "training" not in golden:
        pytest.skip("no training goldens")
    return golden["training"]


@pytest.fixture(scope="module")
def folder(data_root) -> Path:
    return PreparedDataset(data_root, "CHAOST2").folder


@pytest.fixture(scope="module")
def supervoxels_dir(expected) -> Path:
    value = os.environ.get("VIMESANET_SUPERVOXELS_DIR")
    if not value:
        pytest.skip("set VIMESANET_SUPERVOXELS_DIR to run this check")
    path = Path(value)
    for name, file in ARTEFACTS.items():
        if S.read_manifest(path / file)["data_sha256"] != expected["supervoxels"][name]["data_sha256"]:
            pytest.skip(f"{file} holds other supervoxels than the goldens'")
    return path


def strict_excluded(folder: Path, group: str) -> dict[str, list[int]]:
    data = PreparedDataset(folder, CHAOST2)
    depth = {s: data.label(s).shape[0] for s in data.scan_ids()}
    admitted = admissible_slices(data.classmap(), CHAOST2, "strict", depth, group=group, scans=list(depth))
    return {s: sorted(set(range(depth[s])) - set(admitted[s])) for s in depth}


def test_supervoxels_of_one_scan(folder, expected):
    image, spacing = S.read_nifti(folder / "image_1.nii.gz")
    assert S.array_sha256(S.supervoxels_of(image, spacing)) == expected["supervoxels"]["full"]["scan_1"]
    excluded = strict_excluded(folder, "lower")["1"]
    clean, _ = S.clean_supervoxels(image, spacing, excluded, rule=S.STRICT_RULES[("CHAOST2", "lower")])
    assert S.array_sha256(clean) == expected["supervoxels"]["strict_lower"]["scan_1"]


@pytest.mark.skipif(os.environ.get("VIMESANET_FULL") != "1", reason="set VIMESANET_FULL=1 (about 15 minutes)")
@pytest.mark.parametrize("name", list(ARTEFACTS))
def test_supervoxels_of_every_scan(folder, expected, name):
    volumes, _ = S.build_supervoxels(folder, "CHAOST2", group=None if name == "full" else name.split("_")[1])
    data = S.data_sha256({scan: S.array_sha256(v) for scan, v in volumes.items()})
    assert data == expected["supervoxels"][name]["data_sha256"]
    if name == "full":
        assert data == S.ADNET_DATA_SHA256["CHAOST2"]


def config(data_root, supervoxels_dir, cell: str, **overrides) -> TrainConfig:
    values = dict(CELLS[cell])
    artefact = values.pop("artefact")
    values.update(dataset="CHAOST2", data_root=str(data_root), supervoxels=str(supervoxels_dir / ARTEFACTS[artefact]),
                  fold=0, seed=G.SEED, out="unused", init="unused", steps=32, batch=8, device="cpu")
    values.update(overrides)
    return TrainConfig(**values)


def test_cross_scan_pairs(data_root, supervoxels_dir, expected):
    data = PreparedDataset(data_root, "CHAOST2")
    ids = data.scan_ids()
    volumes, _ = S.load_supervoxels(supervoxels_dir / ARTEFACTS["full"], scans=ids)
    scans = {s: ScanSupervoxels(s, volumes[s][:, :256, :256], 200) for s in ids}
    pairs = cross_scan_pairs(data.volumes(ids).images, {s: scans[s].volume for s in ids}, "MR",
                             {s: scans[s].drawable(200) for s in ids})
    text = json.dumps([[p[k] for k in ("a", "b", "s", "t", "iou", "scale", "shift")] for p in pairs])
    assert len(pairs) == expected["cross_scan"]["pairs"]
    assert hashlib.sha256(text.encode()).hexdigest() == expected["cross_scan"]["sha256"]


@pytest.mark.parametrize("cell", list(CELLS))
def test_episode_stream(data_root, supervoxels_dir, expected, cell):
    cfg = config(data_root, supervoxels_dir, cell)
    stream = build_stream(cfg, load_training_data(cfg))
    reference = expected["episodes"][cell]
    digest = hashlib.sha256()
    for index in range(reference["count"]):
        episode = stream[index]
        digest.update(KINDS[episode["kind"]].encode())
        for key in TENSORS:
            digest.update(np.ascontiguousarray(episode[key]).tobytes())
    assert digest.hexdigest() == reference["sha256"]


def test_one_training_step(data_root, supervoxels_dir, imagenet_dir, expected, tmp_path):
    reference = expected["step"]
    init = imagenet_dir / G.IMAGENET["s"]
    cfg = config(data_root, supervoxels_dir, "s1", out=str(tmp_path / "run"), init=str(init), steps=3, batch=1,
                 stop_after=1, commit_every=1)
    previous = torch.get_num_threads()
    torch.set_num_threads(reference["environment"]["threads"])
    try:
        train(cfg, log=None)
    finally:
        torch.set_num_threads(previous)
    from safetensors.torch import load_file

    tensors = load_file(str(tmp_path / "run/checkpoint.safetensors"))
    assert all(torch.isfinite(t).all() for k, t in tensors.items() if t.is_floating_point())
    if not G.same_environment(reference, reference["environment"]["threads"]):
        pytest.skip("bitwise only in the goldens' environment (torch version and threads)")
    for part in ("model", "ema", "optimizer"):
        held = {k: v for k, v in tensors.items() if k.startswith(f"{part}.")}
        assert G.state_sha256(held) == reference[part], part
    assert hashlib.sha256(tensors["rng.cpu"].numpy().tobytes()).hexdigest() == reference["rng"]
