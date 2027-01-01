# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
from __future__ import annotations

import importlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from worlds import SCANS, TINY, make_dataset, make_supervoxels, write_nifti

from vimesanet import hub
from vimesanet.cli import evaluate, prepare, supervoxels, train, weights
from vimesanet.data import supervoxels as S
from vimesanet.models import build_model
from vimesanet.weights import load_model, save_weights, state_sha256

REPO = Path(__file__).resolve().parents[2]
CONFIGS = REPO / "configs" / "fewshot"
COMMANDS = dict(prepare=prepare, supervoxels=supervoxels, train=train, evaluate=evaluate, weights=weights)
TINY_TRAIN = [f"model_overrides={json.dumps(TINY)}", "size=64", "steps=2", "batch=2", "init=null",
              "shell_lr_multiplier=1.0", "commit_every=1", "log_every=1"]
FAST_EVALUATION = ["protocol=EP1", "salts=[0]", "adaptation.steps=2", "adaptation.split=1",
                   "adaptation.read.step=2", "train.size=64"]


@pytest.fixture(autouse=True, scope="module")
def few_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(previous, 2))
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("name", sorted(COMMANDS))
def test_help(name, capsys):
    with pytest.raises(SystemExit) as stop:
        COMMANDS[name].main(["--help"])
    assert stop.value.code == 0 and "usage" in capsys.readouterr().out


def test_console_scripts_point_at_the_commands():
    tomllib = pytest.importorskip("tomllib")
    scripts = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]["scripts"]
    assert sorted(scripts) == [f"vimesanet-{n}" for n in ("evaluate", "prepare", "supervoxels", "train", "weights")]
    for target in scripts.values():
        module, function = target.split(":")
        assert callable(getattr(importlib.import_module(module), function))


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("cli")
    data = make_dataset(root / "data")
    folder = root / "data" / "supervoxels"
    make_supervoxels(folder / "supervoxels_chaost2.npz")
    make_supervoxels(folder / "supervoxels_chaost2_strict_lower.npz", excluded={s: [4, 5] for s in SCANS})
    make_supervoxels(folder / "supervoxels_chaost2_strict_upper.npz", excluded={s: list(range(2, 8)) for s in SCANS})
    return root, data, folder


def run_train(world, config: str, *extra: str) -> None:
    root, data, folder = world
    args = ["--config", str(CONFIGS / config), "--data-root", str(data), "--supervoxels-dir", str(folder),
            "--out", str(root / "runs"), "--seeds", "11", "--folds", "0", "--device", "cpu"]
    for item in TINY_TRAIN:
        args += ["--set", item]
    assert train.main(args + list(extra)) == 0


def run_evaluate(world, configs: list[str], *extra: str) -> None:
    root, data, _ = world
    args = ["--config", *(str(CONFIGS / c) for c in configs), "--data-root", str(data), "--weights",
            str(root / "runs"), "--out", str(root / "results"), "--seeds", "11", "--folds", "0", "--device", "cpu"]
    for item in FAST_EVALUATION:
        args += ["--set", item]
    assert evaluate.main(args + list(extra)) == 0


def test_train_then_evaluate_setting1(world, capsys):
    root = world[0]
    run_train(world, "chaost2_s1.yaml")
    run = root / "runs" / "chaost2_s1" / "seed11" / "fold0"
    record = json.loads((run / "run.json").read_text())
    assert record["status"] == "completed" and record["config"]["setting"] == "s1" and record["steps_done"] == 2
    model = load_model(run / "final_ema.safetensors")
    assert state_sha256(model.state_dict()) == record["final_ema_state_sha256"]
    run_evaluate(world, ["chaost2_s1.yaml"])
    summary = json.loads((root / "results" / "chaost2_s1.json").read_text())
    assert summary["columns"] == ["liver", "right_kidney", "left_kidney", "spleen"]
    assert set(summary["cell_value"]) == {"ges", "t0"} and summary["cell_value"]["ges"]["n_pairs"] == 1
    assert 0.0 <= summary["cell_value"]["ges"]["mean"] <= 100.0
    assert "ViMesaNet-S-IC, tt + ges" in summary["table"] and "ViMesaNet-S-IC, tt + ges" in capsys.readouterr().out
    fold = json.loads((root / "results" / "chaost2_s1" / "seed11_fold0_salt0_tt.json").read_text())
    assert fold["evaluate"]["adaptation"]["steps"] == 2 and fold["scores"]["adaptations"]
    assert {a["form"] for a in fold["scores"]["adaptations"]} == {"tt"}
    before = (root / "results" / "chaost2_s1" / "seed11_fold0_salt0_tt.json").stat().st_mtime_ns
    run_evaluate(world, ["chaost2_s1.yaml"])
    assert (root / "results" / "chaost2_s1" / "seed11_fold0_salt0_tt.json").stat().st_mtime_ns == before

    run_evaluate(world, ["chaost2_s1.yaml"], "--phase-fusion")
    pf = root / "results" / "pf"
    result = json.loads((pf / "chaost2_s1.json").read_text())
    score = json.loads((pf / "chaost2_s1" / "seed11_fold0_salt0_tt.json").read_text())
    assert score["key"] != fold["key"] and result["evaluate"]["phase_fusion"] is True
    assert "tt + PF + ges" in result["table"]
    assert len(score["scores"]["adaptations"]) == len(fold["scores"]["adaptations"])
    assert (root / "results" / "chaost2_s1" / "seed11_fold0_salt0_tt.json").stat().st_mtime_ns == before


def test_strict_groups_train_and_join(world):
    root = world[0]
    run_train(world, "chaost2_strict_lower.yaml")
    run_train(world, "chaost2_strict_upper.yaml")
    for group in ("lower", "upper"):
        record = json.loads((root / "runs" / f"chaost2_strict_{group}" / "seed11" / "fold0" / "run.json").read_text())
        assert record["config"]["group"] == group and record["status"] == "completed"
    run_evaluate(world, ["chaost2_strict_lower.yaml", "chaost2_strict_upper.yaml"], "--form", "zero")
    summary = json.loads((root / "results" / "chaost2_strict.json").read_text())
    assert summary["configs"] == ["chaost2_strict_lower", "chaost2_strict_upper"]
    assert summary["columns"] == ["liver", "right_kidney", "left_kidney", "spleen"]
    unit = summary["units"][0]["values"]["ges"]
    lower = json.loads((root / "results" / "chaost2_strict_lower" / "seed11_fold0_salt0_zero.json").read_text())
    assert {r["class_name"] for r in lower["scores"]["rows"]} == {"right_kidney", "left_kidney"}
    assert set(unit) == {"liver", "right_kidney", "left_kidney", "spleen"}
    with pytest.raises(SystemExit):
        run_evaluate(world, ["chaost2_strict_lower.yaml", "chaost2_s1.yaml"])


def test_missing_weights_name_the_download(world):
    with pytest.raises(FileNotFoundError, match="vimesanet-weights download --run sabs_s1"):
        run_evaluate(world, ["ct2mri.yaml"], "--seeds", "2104")


def test_supervoxels_generate_and_convert(world, tmp_path, monkeypatch):
    _, data, _ = world
    out = tmp_path / "generated.npz"
    assert supervoxels.main(["CHAOST2", "--data-root", str(data), "--out", str(out)]) == 1
    volumes, manifest = S.load_supervoxels(out)
    assert sorted(volumes, key=int) == SCANS and manifest["dataset"] == "CHAOST2"
    folder = tmp_path / "adnet"
    for index, scan in enumerate(SCANS):
        write_nifti(folder / f"superpix-MIDDLE_{scan}.nii.gz", (volumes[scan] + index).astype(np.int32))
    converted = tmp_path / "converted.npz"
    assert supervoxels.main(["CHAOST2", "--from-folder", str(folder), "--out", str(converted)]) == 0
    back, _ = S.load_supervoxels(converted)
    assert all(np.array_equal(back[s], volumes[s] + i) for i, s in enumerate(SCANS))
    monkeypatch.setattr(S, "avx512_features", lambda: ["AVX512F"])
    with pytest.raises(SystemExit, match="NPY_DISABLE_CPU_FEATURES"):
        supervoxels.main(["CHAOST2", "--data-root", str(data), "--out", str(tmp_path / "x.npz")])


def test_prepare_checks_the_archive(tmp_path):
    archive = tmp_path / "CHAOS_Train_Sets.zip"
    archive.write_bytes(b"not the release")
    with pytest.raises(SystemExit, match="MD5"):
        prepare.main(["chaost2", str(archive), "--out", str(tmp_path / "data")])
    with pytest.raises(SystemExit, match="does not exist"):
        prepare.main(["sabs", str(tmp_path / "missing.zip")])
    prepare.check_md5(archive, prepare.md5_file(archive), dataset="sabs")


def release_file(root: Path) -> dict:
    torch.manual_seed(0)
    model = build_model("vimesanet_s_ic", **TINY)
    path = root / hub.fewshot_file("chaost2_s1", 2104, 0)
    save_weights(model, path, metadata=dict(seed="2104", steps="12500", weights="ema"))
    return dict(path=path, model=model)


def test_manifest_writer_and_weights_command(tmp_path, capsys):
    release = tmp_path / "release"
    made = release_file(release)
    patterns = tmp_path / "trained_on.json"
    patterns.write_text(json.dumps({"fewshot/*": "TPU v5e"}))
    spec = importlib.util.spec_from_file_location("write_manifest", REPO / "tools" / "write_manifest.py")
    writer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(writer)
    manifest = tmp_path / "MANIFEST.json"
    assert writer.main(["--release", str(release), "--trained-on", str(patterns), "--out", str(manifest)]) == 0
    (entry,) = hub.read_manifest(manifest)
    assert (entry["cell"], entry["group"], entry["seed"], entry["fold"], entry["steps"]) == ("chaost2_s1", None, 2104,
                                                                                          0, 12500)
    assert entry["state_sha256"] == state_sha256(made["model"].state_dict()) and entry["trained_on"] == "TPU v5e"
    assert entry["sha256"] == hub.file_sha256(made["path"]) and entry["weights"] == "ema"
    assert json.loads((release / hub.MANIFEST).read_text()) == json.loads(manifest.read_text())
    common = ["--manifest", str(manifest), "--out", str(release)]
    assert weights.main(["list", *common]) == 0 and "1 files" in capsys.readouterr().out
    assert weights.main(["verify", *common]) == 0 and "ok" in capsys.readouterr().out
    assert weights.main(["download", "--run", "chaost2_s1", *common]) == 0
    with pytest.raises(SystemExit, match="no files of"):
        weights.main(["download", "--run", "sabs_s1", *common])
    with pytest.raises(SystemExit, match="not in the manifest"):
        weights.main(["download", "vimesanet_b_in1k_e300.safetensors", *common])
    data = bytearray(made["path"].read_bytes())
    data[-1] ^= 0xFF
    made["path"].write_bytes(bytes(data))
    assert weights.main(["verify", *common]) == 1 and "differs" in capsys.readouterr().out
    patterns.write_text(json.dumps({"fewshot/*": "laptop"}))
    with pytest.raises(SystemExit):
        writer.main(["--release", str(release), "--trained-on", str(patterns), "--out", str(manifest)])
