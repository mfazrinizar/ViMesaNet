# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""The configuration of one training run (one dataset, setting, fold and seed).

The released models share one recipe: ViMesaNet-S-IC from the ImageNet-1k ViMesaNet-S weights, batch 8, AdamW at
6e-4 for the new parts and 6e-5 for the trunk, weight decay 0.05, clip 1.0, warm-up ``steps // 20`` then cosine, the
moving average with cap 0.999, and :class:`~vimesanet.data.episodes.EpisodeSettings`' defaults. Lengths: 12,500 steps,
except strict Setting 2 on CHAOST2 (4,500 steps for the kidneys, 3,000 for liver and spleen). In strict Setting 2 an
empty end band keeps the episode present (``empty_band="present"``, set by :meth:`TrainConfig.episode_settings`).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field

from ..data.episodes import EpisodeSettings
from ..data.gin_ipa import GinIpaSettings
from ..data.settings import SETTINGS
from .optim import default_warmup

SESSION_FIELDS = ("out", "resume", "commit_every", "stop_after", "workers", "device", "keep_raw", "evaluation",
                  "log_every")


@dataclass
class TrainConfig:
    """One training run.

    Attributes:
        dataset: ``CHAOST2``, ``SABS`` or ``CMR``.
        data_root: the prepared datasets' root (or the dataset's folder).
        supervoxels: the supervoxel artefact (:mod:`vimesanet.data.supervoxels`; the strict artefact of the group in
            strict Setting 2) and, optionally, its SHA-256.
        fold, seed: the training fold and the seed of the weights' initialisation and of the episodes.
        setting, group: ``s1``, ``strict`` (with ``group`` ``lower`` or ``upper``) or ``lenient``.
        init, init_sha256: the ImageNet-1k ViMesaNet weights loaded into the trunk (``None`` trains from scratch).
        model, model_overrides: a name of :mod:`vimesanet.models.registry` and its overrides.
        size: the training slices' side (the prepared slices are cropped to it).
        steps, warmup, batch, microbatch: optimiser steps, warm-up steps (default ``max(1, steps // 20)``), episodes per
            step and, optionally, episodes per forward pass (gradients accumulated over the batch).
        lr, shell_lr_multiplier, weight_decay, betas, eps, clip: the optimiser (:mod:`vimesanet.training.optim`).
        ema_decay: the moving average's cap (:mod:`vimesanet.training.ema`).
        first_pass_weight: the weight of the first transductive pass in the loss.
        episodes: :class:`EpisodeSettings` overrides (a mapping).
        out: the run's folder. resume: continue from its checkpoint. commit_every: steps between checkpoints.
        stop_after: stop (resumably) once this many steps are done. workers: episode loader processes.
        device: ``auto``, ``cpu`` or ``cuda[:k]``. keep_raw: also write the final raw weights.
        evaluation: protocols scored with the final weights after training (none by default: they read the fold's
            held-out scans). log_every: steps per log row.
    """

    dataset: str
    data_root: str
    supervoxels: str
    fold: int
    seed: int
    out: str
    setting: str = "s1"
    group: str | None = None
    supervoxels_sha256: str | None = None
    init: str | None = None
    init_sha256: str | None = None
    model: str = "vimesanet_s_ic"
    model_overrides: dict = field(default_factory=dict)
    size: int = 256
    steps: int = 12500
    warmup: int | None = None
    batch: int = 8
    microbatch: int | None = None
    lr: float = 6e-4
    shell_lr_multiplier: float = 0.1
    weight_decay: float = 0.05
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    clip: float = 1.0
    ema_decay: float = 0.999
    first_pass_weight: float = 1.0
    episodes: dict = field(default_factory=dict)
    resume: bool = True
    commit_every: int = 500
    stop_after: int | None = None
    workers: int = 0
    device: str = "auto"
    keep_raw: bool = True
    evaluation: tuple[str, ...] = ()
    log_every: int = 50

    def __post_init__(self) -> None:
        self.betas = tuple(float(b) for b in self.betas)
        self.evaluation = tuple(self.evaluation)
        if self.warmup is None:
            self.warmup = default_warmup(self.steps)
        if self.setting not in SETTINGS:
            raise ValueError(f"setting must be one of {SETTINGS}")
        if (self.setting == "strict") != (self.group is not None):
            raise ValueError("strict Setting 2 needs a group; the other settings have none")
        if min(self.steps, self.batch, self.warmup, self.commit_every, self.log_every) < 1 or self.workers < 0:
            raise ValueError("steps, batch, warmup, commit_every and log_every must be positive, workers >= 0")
        if self.microbatch is not None and (self.microbatch < 1 or self.batch % self.microbatch):
            raise ValueError("microbatch must divide the batch")
        if self.stop_after is not None and not 1 <= self.stop_after <= self.steps:
            raise ValueError("stop_after must be a step in [1, steps]")
        if (self.init is None) and self.shell_lr_multiplier != 1.0:
            raise ValueError("without ImageNet weights the trunk trains at the learning rate (shell_lr_multiplier 1)")
        unknown = set(self.episodes) - {f.name for f in dataclasses.fields(EpisodeSettings)}
        if unknown:
            raise ValueError(f"unknown episode settings {sorted(unknown)}")

    @property
    def n_episodes(self) -> int:
        return self.steps * self.batch

    def episode_settings(self) -> EpisodeSettings:
        """The episode stream's settings: the defaults, ``empty_band="present"`` under strict Setting 2, then
        ``episodes``."""
        values = dict(empty_band="present" if self.setting == "strict" else "far")
        values.update(self.episodes)
        if isinstance(values.get("gin"), Mapping):
            values["gin"] = GinIpaSettings(**{k: tuple(v) if k == "kernels" else v for k, v in values["gin"].items()})
        if "augmentation" in values:
            values["augmentation"] = dict(values["augmentation"])
        return EpisodeSettings(**values)

    def to_dict(self) -> dict:
        out = dataclasses.asdict(self)
        out["betas"], out["evaluation"] = list(self.betas), list(self.evaluation)
        return out

    @classmethod
    def from_dict(cls, values: Mapping) -> TrainConfig:
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(values) - known
        if unknown:
            raise ValueError(f"unknown training options {sorted(unknown)}")
        return cls(**dict(values))

    def key(self, data: Mapping) -> str:
        """SHA-256 of what fixes the trajectory: every option but the session's (:data:`SESSION_FIELDS`), the episode
        settings as used, and the data the run reads (``data``)."""
        options = {k: v for k, v in self.to_dict().items() if k not in SESSION_FIELDS}
        text = json.dumps(dict(options=options, episodes=self.episode_settings().record(), data=dict(data)),
                          sort_keys=True, default=str)
        return hashlib.sha256(text.encode()).hexdigest()
