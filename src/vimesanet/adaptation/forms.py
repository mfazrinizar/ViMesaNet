# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Adaptation forms and the adaptation recipe.

=========  =====  ========================================================================================
form       steps  second episode's view
=========  =====  ========================================================================================
``zero``   0      none: the trained weights are read as they are
``tt``     200    ``signal`` (the reported form, the default)
``vt``     200    ``size`` then ``signal``
``ts15``   200    ``shift`` with probability 0.15, then ``signal``
``ts30``   200    ``shift`` with probability 0.30, then ``signal``
``vs15``   200    ``shift`` with probability 0.15 then ``signal``; otherwise ``size`` then ``signal``
=========  =====  ========================================================================================

Every adapting form shares the trajectory: AdamW (lr 3e-4, betas (0.9, 0.999), eps 1e-8, weight decay 0.05, no
schedule) on the parts not taken from the ImageNet backbone (the support reads, the decoder and the stride-1 stem
branch); each step averages the gradients of episode 1 and episode 2 (:mod:`vimesanet.adaptation.episodes`), clips the
global gradient norm to 1 and updates an exponential moving average (decay 0.97) of the adapted parameters, started
from the trained weights. The read weights are ``theta + alpha (ema_T - theta)``: the trained weights moved by
``alpha = 0.75`` towards the moving average at the last step ``T = 200``. All forms draw from the same seed, so they
share episode 1, the second episode's query slices and every augmentation draw, and differ only by the view.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .episodes import EpisodeSettings, View

NEW_PREFIXES = ("reads.", "decoder.", "backbone.stem.stride1.")


@dataclass(frozen=True)
class ReadPoint:
    """Which weights an adaptation is read with: ``theta + alpha (source_step - theta)``, ``source`` ``"ema"`` (the
    moving average) or ``"last"`` (the iterate) after ``step`` updates."""

    step: int = 200
    source: str = "ema"
    alpha: float = 0.75

    def __post_init__(self) -> None:
        if self.source not in ("ema", "last") or self.step < 0 or not 0.0 <= self.alpha <= 1.0:
            raise ValueError(f"invalid read point {self}")

    @property
    def name(self) -> str:
        """``s<step>anc<100 alpha>`` with an ``e`` suffix for the moving average (``s200anc75e``)."""
        return f"s{self.step}anc{int(round(self.alpha * 100))}{'e' if self.source == 'ema' else ''}"


@dataclass(frozen=True)
class AdaptationForm:
    """A form (module docstring): ``steps`` updates (0: no adaptation), the second episode's ``view`` and its loss
    weight, the learning rate, the moving-average decay and the read point; ``split`` marks an intermediate state
    that is kept (its reads are available as ablations)."""

    name: str
    steps: int = 200
    view: View | None = field(default_factory=lambda: View("signal"))
    second_weight: float = 1.0
    lr: float = 3e-4
    ema_decay: float = 0.97
    split: int | None = 100
    read: ReadPoint = field(default_factory=ReadPoint)

    @property
    def adapts(self) -> bool:
        return self.steps > 0


FORMS: dict[str, AdaptationForm] = {
    "zero": AdaptationForm("zero", steps=0, view=None, split=None, read=ReadPoint(step=0, source="last", alpha=1.0)),
    "tt": AdaptationForm("tt", view=View("signal")),
    "vt": AdaptationForm("vt", view=View("size")),
    "ts15": AdaptationForm("ts15", view=View("shift", shift=0.15, base="signal")),
    "ts30": AdaptationForm("ts30", view=View("shift", shift=0.30, base="signal")),
    "vs15": AdaptationForm("vs15", view=View("shift", shift=0.15, base="size")),
}
DEFAULT_FORM = "tt"


def form(name: str | AdaptationForm) -> AdaptationForm:
    """A registered form by name (or the form itself)."""
    if isinstance(name, AdaptationForm):
        return name
    if name not in FORMS:
        raise ValueError(f"unknown adaptation form {name!r}; choose from {sorted(FORMS)}")
    return FORMS[name]


@dataclass(frozen=True)
class Recipe:
    """The optimisation and episode settings shared by every form (those of the released models' training)."""

    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    weight_decay: float = 0.05
    clip: float = 1.0
    first_pass_weight: float = 1.0
    prefixes: tuple[str, ...] = NEW_PREFIXES
    episodes: EpisodeSettings = field(default_factory=EpisodeSettings)
