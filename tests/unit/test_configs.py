# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from vimesanet import hub
from vimesanet.adaptation import FORMS, Recipe
from vimesanet.cli.config import EvaluationSpec, apply_overrides, config_from_dict, load_config
from vimesanet.data.episodes import EpisodeSettings
from vimesanet.models import build_model, model_config

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
# name: dataset, setting, group, steps (None: no training; 6,000 for both strict CT groups), protocol, salts, value, source
EXPECTED = {
    "chaost2_s1": ("CHAOST2", "s1", None, 12500, "EP1-ADNet", (0,), "run", None),
    "sabs_s1": ("SABS", "s1", None, 12500, "EP1-ADNet", (0,), "run", None),
    "chaost2_lenient": ("CHAOST2", "lenient", None, 12500, "EP1-ADNet", (0,), "run", None),
    "sabs_lenient": ("SABS", "lenient", None, 12500, "EP1-ADNet", (0,), "run", None),
    "chaost2_strict_lower": ("CHAOST2", "strict", "lower", 4500, "EP1", (0, 1, 2), "run", None),
    "chaost2_strict_upper": ("CHAOST2", "strict", "upper", 3000, "EP1", (0, 1, 2), "run", None),
    "sabs_strict_lower": ("SABS", "strict", "lower", 6000, "EP1", (0, 1, 2), "run", None),
    "sabs_strict_upper": ("SABS", "strict", "upper", 6000, "EP1", (0, 1, 2), "run", None),
    "cmr": ("CMR", "s1", None, 12500, "EP1-ADNet", (0,), "run", None),
    "ct2mri": ("CHAOST2", "s1", None, None, "EP1-ADNet", (0,), "pooled", "sabs_s1"),
    "mri2ct": ("SABS", "s1", None, None, "EP1-ADNet", (0,), "pooled", "chaost2_s1"),
}


def normalised(value):
    return json.loads(json.dumps(value))


def test_every_cell_has_a_configuration():
    assert sorted(p.stem for p in (CONFIGS / "fewshot").glob("*.yaml")) == sorted(EXPECTED)


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_fewshot_configuration(name, tmp_path):
    dataset, setting, group, steps, protocol, salts, value, source = EXPECTED[name]
    config = load_config(CONFIGS / "fewshot" / f"{name}.yaml")
    assert (config.name, config.dataset, config.setting, config.group) == (name, dataset, setting, group)
    assert config.seeds == (2104, 2105, 2106) and config.folds == (0, 1, 2, 3, 4)
    spec = config.evaluate
    assert (spec.protocol, spec.form, spec.rule, spec.salts, spec.value, spec.source) == (protocol, "tt", "ges", salts,
                                                                                         value, source)
    assert spec.adaptation_form() == FORMS["tt"] and spec.adaptation_recipe() == Recipe()
    assert config.source == (source or name)
    if steps is None:
        assert config.train is None
        with pytest.raises(ValueError, match="no training section"):
            config.train_config(seed=2104, fold=0, data_root="d", out="o")
        return
    run = config.train_config(seed=2105, fold=3, data_root=tmp_path / "data", out=tmp_path / "runs",
                              supervoxels_dir=tmp_path / "sv", weights_dir=tmp_path / "w")
    assert (run.dataset, run.setting, run.group, run.seed, run.fold) == (dataset, setting, group, 2105, 3)
    assert run.steps == steps
    assert run.warmup == max(1, run.steps // 20)
    assert (run.model, run.model_overrides, run.size, run.batch, run.microbatch) == ("vimesanet_s_ic", {}, 256, 8, None)
    assert (run.lr, run.shell_lr_multiplier, run.weight_decay, run.betas, run.eps, run.clip) == (
        6e-4, 0.1, 0.05, (0.9, 0.999), 1e-8, 1.0)
    assert (run.ema_decay, run.first_pass_weight, run.evaluation) == (0.999, 1.0, ())
    assert run.init == str(tmp_path / "w" / hub.imagenet_file("s"))
    expected_sv = f"supervoxels_{dataset.lower()}" + (f"_strict_{group}" if group else "") + ".npz"
    assert run.supervoxels == str(tmp_path / "sv" / expected_sv)
    assert run.out == str(tmp_path / "runs" / name / "seed2105" / "fold3")
    default = EpisodeSettings(empty_band="present" if setting == "strict" else "far")
    assert normalised(run.episode_settings().record()) == normalised(default.record())


@pytest.mark.parametrize("size", ["t", "s", "b"])
def test_imagenet_configuration(size):
    values = yaml.safe_load((CONFIGS / "imagenet" / f"vimesanet_{size}.yaml").read_text())
    assert values["model"] == f"vimesanet_{size}" and values["weights"] == hub.imagenet_file(size)
    config = values["config"]
    assert normalised(build_model(f"vimesanet_{size}").config) == normalised(config)
    assert all(normalised(config[k]) == normalised(v) for k, v in model_config(f"vimesanet_{size}").items())


def test_strict_configurations_pair_up():
    for dataset in ("chaost2", "sabs"):
        lower, upper = (load_config(CONFIGS / "fewshot" / f"{dataset}_strict_{g}.yaml") for g in ("lower", "upper"))
        assert lower.cell == upper.cell == f"{dataset}_strict"
        assert lower.class_names() + upper.class_names() == ["right_kidney", "left_kidney", "liver", "spleen"]


def test_overrides_and_refusals():
    values = apply_overrides(dict(train=dict(steps=10)), ["train.steps=20", "evaluate.adaptation.steps=2",
                                                          "train.betas=[0.5, 0.9]"])
    assert values["train"] == dict(steps=20, betas=[0.5, 0.9]) and values["evaluate"]["adaptation"]["steps"] == 2
    with pytest.raises(ValueError):
        apply_overrides({}, ["steps"])
    spec = EvaluationSpec(adaptation=dict(steps=2, split=1))
    form = spec.adaptation_form()
    assert (form.name, form.steps, form.split, form.read.step, form.read.alpha) == ("tt", 2, 1, 2, 0.75)
    assert EvaluationSpec(form="zero", adaptation=dict(steps=2)).adaptation_form() == FORMS["zero"]
    for bad in (dict(form="nope"), dict(rule="nope"), dict(protocol="EP3"), dict(value="nope"), dict(salts=[]),
                dict(adaptation=dict(nope=1)), dict(adaptation=dict(steps=2, read=dict(step=200)))):
        with pytest.raises(ValueError):
            EvaluationSpec(**bad)
    base = dict(name="x", cell="x", dataset="CHAOST2")
    with pytest.raises(ValueError):
        config_from_dict(dict(base, nope=1))
    with pytest.raises(ValueError):
        config_from_dict(dict(base, train=dict(seed=1)))
    with pytest.raises(ValueError):
        config_from_dict(dict(base, setting="strict"))


def test_release_names():
    path = hub.fewshot_file("chaost2_strict_lower", 2104, 3)
    assert path == "fewshot/chaost2_strict_lower/vimesanet_s_ic_chaost2_strict_lower_seed2104_fold3.safetensors"
    assert hub.parse_file(path) == dict(run="chaost2_strict_lower", cell="chaost2_strict", group="lower", seed=2104,
                                        fold=3)
    assert hub.parse_file(hub.imagenet_file("b"))["cell"] == "imagenet"
    with pytest.raises(ValueError):
        hub.parse_file("fewshot/chaost2_s1/other_name.safetensors")
    config = load_config(CONFIGS / "fewshot" / "ct2mri.yaml")
    assert config.weights_candidates("w", 2106, 4)[0] == Path("w") / hub.fewshot_file("sabs_s1", 2106, 4)


def test_manifest_lists_every_released_model():
    entries = {entry["file"]: entry for entry in hub.read_manifest(CONFIGS.parent / "weights" / hub.MANIFEST)}
    trained = [p.stem for p in sorted((CONFIGS / "fewshot").glob("*.yaml")) if p.stem not in ("ct2mri", "mri2ct")]
    fewshot = {hub.fewshot_file(run, seed, fold) for run in trained for seed in (2104, 2105, 2106) for fold in range(5)}
    assert set(entries) == fewshot | {hub.imagenet_file(size) for size in hub.SIZES}
    for file in fewshot:
        config = load_config(CONFIGS / "fewshot" / f"{hub.parse_file(file)['run']}.yaml")
        assert entries[file]["steps"] == config.train["steps"] and entries[file]["weights"] == "ema"


def test_strict_evaluation_cannot_drop_a_missing_group_draw():
    from vimesanet.cli.evaluate import combine

    configs = [load_config(CONFIGS / "fewshot" / f"sabs_strict_{group}.yaml") for group in ("lower", "upper")]
    lower, upper = configs
    assert lower.evaluate == upper.evaluate
    with pytest.raises(ValueError, match="seed, fold and draw keys"):
        combine(configs, {lower.name: {(2104, 0, 0): {}}, upper.name: {}})
