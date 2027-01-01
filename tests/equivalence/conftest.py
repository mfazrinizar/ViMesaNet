# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Inputs of the equivalence checks, given by environment variables (each check is skipped without its inputs):

    VIMESANET_FEWSHOT_WEIGHTS   released ViMesaNet-S-IC weights of the CHAOST2 strict Setting 2 upper-group model
                                (seed 2104, fold 0)
    VIMESANET_IMAGENET_DIR      the folder of the released ImageNet backbones (vimesanet_{t,s,b}_in1k_e300.safetensors)
    VIMESANET_DATA_ROOT         the prepared datasets' root (holding CHAOST2/chaos_MR_T2_normalized)
    VIMESANET_SUPERVOXELS_DIR   the CHAOST2 supervoxel artefacts (supervoxels_chaost2.npz, supervoxels_chaost2_strict_
                                lower.npz, supervoxels_chaost2_strict_upper.npz) for the training checks
    VIMESANET_FULL              1: also run the full 200-step adaptation check (about 30 minutes on 8 CPU threads) and
                                generate every CHAOST2 supervoxel volume (about 10 minutes)

The outputs are compared with the golden fixtures (tests/fixtures/equivalence_golden.json).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import golden as G
import inputs
import pytest
import torch


def _path(variable: str) -> Path:
    value = os.environ.get(variable)
    if not value:
        pytest.skip(f"set {variable} to run this check")
    path = Path(value)
    if not path.exists():
        pytest.skip(f"{variable}={value} does not exist")
    return path


@pytest.fixture(scope="session")
def fewshot_weights() -> Path:
    return _path("VIMESANET_FEWSHOT_WEIGHTS")


@pytest.fixture(scope="session")
def imagenet_dir() -> Path:
    return _path("VIMESANET_IMAGENET_DIR")


@pytest.fixture(scope="session")
def data_root() -> Path:
    return _path("VIMESANET_DATA_ROOT")


@pytest.fixture(scope="session")
def golden() -> dict:
    return json.loads(G.GOLDEN.read_text())


@pytest.fixture(scope="session", autouse=True)
def reference_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(inputs.THREADS)
    yield
    torch.set_num_threads(previous)
