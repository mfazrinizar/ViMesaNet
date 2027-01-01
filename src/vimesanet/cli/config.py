# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""The few-shot configuration files (``configs/fewshot/*.yaml``): one per reported cell, and one per test group in
strict Setting 2.

Top level: ``name`` (the runs' name: output folders and released files), ``cell``, ``title``, ``dataset``, ``setting``
and ``group`` (as in :mod:`vimesanet.data.settings`), ``seeds`` and ``folds``. ``train`` holds the options of
:class:`~vimesanet.training.TrainConfig` other than those of the run itself (dataset, data root, setting, group, seed,
fold, output folder); ``init`` and ``supervoxels`` are file names resolved against the weights folder and the
supervoxels folder. ``evaluate`` is an :class:`EvaluationSpec`. A cross-domain configuration has no ``train`` section:
it scores the runs of ``evaluate.source`` on its own dataset.
"""
from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from ..adaptation.forms import FORMS, AdaptationForm, ReadPoint, Recipe
from ..data.datasets import dataset
from ..data.normalize import CROP
from ..data.settings import scored_classes
from ..evaluation.decoding import RULES
from ..evaluation.protocols import PROTOCOLS
from ..hub import fewshot_file
from ..training.config import TrainConfig

RUN_FIELDS = ("dataset", "data_root", "fold", "seed", "out", "setting", "group")
TOP_FIELDS = ("name", "cell", "title", "dataset", "setting", "group", "seeds", "folds", "train", "evaluate")
ADAPTATION_FIELDS = ("steps", "split", "lr", "ema_decay", "second_weight", "read")
RECIPE_FIELDS = ("betas", "eps", "weight_decay", "clip", "first_pass_weight")
VALUES = ("run", "pooled")


def _yaml():
    try:
        import yaml
    except ImportError as error:
        raise ImportError("reading configuration files needs PyYAML: pip install pyyaml") from error
    return yaml


@dataclass(frozen=True)
class EvaluationSpec:
    """How a configuration's models are scored.

    Attributes:
        protocol: ``EP1`` (strict Setting 2) or ``EP1-ADNet`` (the other cells).
        form: the test-time adaptation form (:data:`vimesanet.adaptation.FORMS`; ``tt`` is the reported one).
        rule: the per-slice decision rule (:data:`vimesanet.evaluation.RULES`; ``ges`` is the reported one).
        phase_fusion: fuse aligned logits from five paired support and query views before thresholding.
        salts: the adaptation draws averaged per (seed, fold).
        value: ``run`` (the mean over query scans per class, then over classes) or ``pooled`` (cross-domain: the
            tallies pooled over a fold's query scans per class).
        source: the runs scored (another configuration's name) for a cross-domain cell; ``None``: this one's.
        adaptation: the form's trajectory (``steps``, ``split``, ``lr``, ``ema_decay``, ``second_weight`` and the read
            point ``read: {step, source, alpha}``), applied to every adapting form.
        recipe: the adaptation's optimiser (``betas``, ``eps``, ``weight_decay``, ``clip``, ``first_pass_weight``).
    """

    protocol: str = "EP1-ADNet"
    form: str = "tt"
    rule: str = "ges"
    salts: tuple[int, ...] = (0,)
    value: str = "run"
    source: str | None = None
    adaptation: dict = field(default_factory=dict, hash=False)
    recipe: dict = field(default_factory=dict, hash=False)
    phase_fusion: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "salts", tuple(int(s) for s in self.salts))
        if not isinstance(self.phase_fusion, bool):
            raise ValueError("phase_fusion must be true or false")
        if self.protocol not in PROTOCOLS:
            raise ValueError(f"protocol must be one of {PROTOCOLS}")
        if self.form not in FORMS:
            raise ValueError(f"form must be one of {sorted(FORMS)}")
        if self.rule not in RULES:
            raise ValueError(f"rule must be one of {RULES}")
        if self.value not in VALUES:
            raise ValueError(f"value must be one of {VALUES}")
        if not self.salts or min(self.salts) < 0:
            raise ValueError("salts must be non-negative and at least one")
        unknown = (set(self.adaptation) - set(ADAPTATION_FIELDS)) | (set(self.recipe) - set(RECIPE_FIELDS))
        if unknown:
            raise ValueError(f"unknown adaptation options {sorted(unknown)}")
        self.adaptation_form()

    @property
    def cross_domain(self) -> bool:
        return self.source is not None

    def adaptation_form(self, name: str | None = None) -> AdaptationForm:
        """The form ``name`` (default :attr:`form`) with the configured trajectory; ``zero`` is never changed."""
        base = FORMS[name or self.form]
        if not base.adapts:
            return base
        values = dict(self.adaptation)
        steps = int(values.get("steps", base.steps))
        read = dict(values.pop("read", {}))
        point = ReadPoint(step=int(read.get("step", steps)), source=read.get("source", base.read.source),
                          alpha=float(read.get("alpha", base.read.alpha)))
        if point.step > steps:
            raise ValueError(f"the read step {point.step} exceeds the adaptation's {steps} steps")
        return dataclasses.replace(base, **values, read=point)

    def adaptation_recipe(self) -> Recipe:
        values = dict(self.recipe)
        if "betas" in values:
            values["betas"] = tuple(float(b) for b in values["betas"])
        return Recipe(**values)

    def record(self) -> dict:
        values = json.loads(json.dumps(dataclasses.asdict(self)))
        if not self.phase_fusion:
            del values["phase_fusion"]  # Preserve the single-view cache key.
        return values


@dataclass
class RunConfig:
    """One configuration file (module docstring)."""

    name: str
    cell: str
    dataset: str
    setting: str = "s1"
    group: str | None = None
    title: str = ""
    seeds: tuple[int, ...] = (2104, 2105, 2106)
    folds: tuple[int, ...] = (0, 1, 2, 3, 4)
    train: dict | None = None
    evaluate: EvaluationSpec = field(default_factory=EvaluationSpec)
    path: str | None = None

    def __post_init__(self) -> None:
        self.seeds, self.folds = tuple(int(s) for s in self.seeds), tuple(int(f) for f in self.folds)
        self.classes()
        if self.train is not None:
            clash = set(self.train) & set(RUN_FIELDS)
            unknown = set(self.train) - {f.name for f in dataclasses.fields(TrainConfig)}
            if clash or unknown:
                raise ValueError(f"{self.name}: train options {sorted(clash | unknown)} are not allowed here")

    @property
    def spec(self):
        return dataset(self.dataset)

    @property
    def size(self) -> int:
        """The side of the slices the models read (the training size; 256 without a training section)."""
        return int((self.train or {}).get("size", CROP))

    @property
    def source(self) -> str:
        """The name of the runs this configuration scores."""
        return self.evaluate.source or self.name

    def classes(self) -> tuple[int, ...]:
        """The scored classes, in reporting order."""
        return scored_classes(self.spec, self.setting, self.group)

    def class_names(self) -> list[str]:
        return [self.spec.class_name(c) for c in self.classes()]

    def run_dir(self, out: str | Path, seed: int, fold: int) -> Path:
        return Path(out) / self.name / f"seed{int(seed)}" / f"fold{int(fold)}"

    def train_config(self, *, seed: int, fold: int, data_root: str | Path, out: str | Path,
                     supervoxels_dir: str | Path = "data/supervoxels", weights_dir: str | Path = "weights",
                     overrides: Mapping | None = None) -> TrainConfig:
        """The :class:`TrainConfig` of one run (``out``: the runs' root; the run writes to :meth:`run_dir`)."""
        if self.train is None:
            raise ValueError(f"{self.name} has no training section (it scores the runs of {self.source})")
        values = dict(self.train)
        values.update(overrides or {})
        values["supervoxels"] = str(_resolve(values["supervoxels"], supervoxels_dir))
        if values.get("init") is not None:
            values["init"] = str(_resolve(values["init"], weights_dir))
        values.update(dataset=self.dataset, data_root=str(data_root), setting=self.setting, group=self.group,
                      seed=int(seed), fold=int(fold), out=str(self.run_dir(out, seed, fold)))
        return TrainConfig.from_dict(values)

    def weights_candidates(self, root: str | Path, seed: int, fold: int) -> list[Path]:
        """Where the moving-average weights of run (seed, fold) of :attr:`source` may be under ``root``: the release
        layout, a flat folder, or a training output root."""
        release = fewshot_file(self.source, seed, fold)
        root = Path(root)
        return [root / release, root / Path(release).name,
                root / self.source / f"seed{int(seed)}" / f"fold{int(fold)}" / "final_ema.safetensors"]

    def weights_path(self, root: str | Path, seed: int, fold: int) -> Path:
        candidates = self.weights_candidates(root, seed, fold)
        for path in candidates:
            if path.is_file():
                return path
        tried = ", ".join(str(p) for p in candidates)
        raise FileNotFoundError(f"no weights of {self.source} seed {seed} fold {fold} (tried {tried}); download them "
                                f"with: vimesanet-weights download --run {self.source}")


def _resolve(name: str | Path, folder: str | Path) -> Path:
    path = Path(name)
    return path if path.is_absolute() else Path(folder) / path


def parse_value(text: str):
    """A command-line value as YAML (numbers, booleans, null, lists and mappings; anything else a string)."""
    return _yaml().safe_load(text)


def apply_overrides(values: Mapping, assignments: Iterable[str]) -> dict:
    """``values`` with ``key=value`` or ``key.sub=value`` assignments applied (values parsed by :func:`parse_value`)."""
    out = json.loads(json.dumps(values))
    for assignment in assignments:
        key, sep, text = assignment.partition("=")
        if not sep or not key:
            raise ValueError(f"an override is key=value, not {assignment!r}")
        *parents, leaf = key.split(".")
        node = out
        for part in parents:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise ValueError(f"{key}: {part} is not a section")
        node[leaf] = parse_value(text)
    return out


def config_from_dict(values: Mapping, path: str | None = None) -> RunConfig:
    unknown = set(values) - set(TOP_FIELDS)
    if unknown:
        raise ValueError(f"unknown configuration keys {sorted(unknown)}")
    values = dict(values)
    evaluate = EvaluationSpec(**dict(values.pop("evaluate", None) or {}))
    return RunConfig(**values, evaluate=evaluate, path=path)


def load_config(path: str | Path, overrides: Sequence[str] = ()) -> RunConfig:
    """Read a configuration file, with ``key=value`` overrides (``train.steps=100``, ``evaluate.form=vt``)."""
    values = _yaml().safe_load(Path(path).read_text())
    if not isinstance(values, dict):
        raise ValueError(f"{path} is not a configuration mapping")
    return config_from_dict(apply_overrides(values, overrides), path=str(path))
