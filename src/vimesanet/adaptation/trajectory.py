# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""One test-time support adaptation: the trajectory and its read weights.

:func:`adapt` adapts a ViMesaNet-IC model in place on the self-episodes of one support slice and returns an
:class:`Adaptation` that holds the trained weights, the states kept along the trajectory and the record of every step.
:func:`use_weights` then loads the weights of a read point, and :func:`restore` puts the trained weights back.

The step (``t = 0 .. steps - 1``, the model in training mode, so stochastic depth is active in the frozen trunk):

1. episode 2's forward pass, loss and gradients, computed inside a fork of the CPU random generator seeded with the
   second episode's stochastic-depth seed (so episode 1's stochastic depth is not shifted by it);
2. episode 1's forward pass, loss and backward pass; then ``grad = (grad_1 + w grad_2) / (1 + w)`` with ``w = 1``;
3. global gradient-norm clipping; a non-finite loss or norm ends the adaptation before the update;
4. the AdamW update and the moving-average update ``ema = d ema + (1 - d) theta``.

The global generator is seeded with the adaptation seed before the first step. Results are bit-reproducible on one
machine for a fixed thread count; see the documentation of the equivalence checks for what changes across devices.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import Tensor, nn

from ..training.losses import passes_loss
from .episodes import cross_episode, second_episode
from .forms import AdaptationForm, ReadPoint, Recipe, form
from .seeds import drop_seed, second_seed

TENSOR_KEYS = ("support_img", "support_mask", "query_img", "query_mask")


@dataclass
class Adaptation:
    """The outcome of :func:`adapt`.

    Attributes:
        form: the adaptation form.
        seed, seed2: the adaptation seed and the second episode's seed.
        names: the adapted parameters (the others are never changed).
        kept: name -> the trained weights before the adaptation.
        states: step -> ``{"last": {name: tensor}, "ema": {name: tensor}}`` after that many updates (the split step and
            the last step).
        losses, losses1, norms: per step, the combined loss, episode 1's loss and the pre-clip gradient norm.
        pairs, pairs2: per step, the (support, query) slice indices of episode 1 and episode 2.
        nonfinite: ``{"step": t, "what": "loss" | "gradient norm"}`` when a step was not finite, else ``None``.
    """

    form: AdaptationForm
    seed: int
    seed2: int | None
    names: list[str]
    kept: dict[str, Tensor]
    states: dict[int, dict[str, dict[str, Tensor]]] = field(default_factory=dict)
    losses: list[float] = field(default_factory=list)
    losses1: list[float] = field(default_factory=list)
    norms: list[float] = field(default_factory=list)
    pairs: list[list[int]] = field(default_factory=list)
    pairs2: list[list[int]] = field(default_factory=list)
    nonfinite: dict | None = None

    @property
    def updates(self) -> int:
        return len(self.norms) if self.nonfinite is None else self.nonfinite["step"]

    def weights(self, read: ReadPoint | None = None) -> dict[str, Tensor]:
        """The weights of a read point (default: the form's): ``kept + alpha (source - kept)`` per adapted parameter.

        A read point after a non-finite step reads the trained weights; a step-``k`` state reached before the
        non-finite step is kept and read."""
        read = self.form.read if read is None else read
        if read.step == 0 or read.alpha == 0.0:
            return dict(self.kept)
        state = self.states.get(read.step)
        if state is None:
            if self.nonfinite is not None or not self.form.adapts:
                return dict(self.kept)
            raise ValueError(f"the adaptation kept no state at step {read.step} (kept: {sorted(self.states)})")
        source = state[read.source]
        if read.alpha == 1.0:
            return dict(source)
        return {n: self.kept[n] + read.alpha * (source[n] - self.kept[n]) for n in self.names}

    def record(self) -> dict:
        """A JSON-ready record of the trajectory (no tensors)."""
        return dict(form=self.form.name, seed=self.seed, seed2=self.seed2, steps=self.form.steps, updates=self.updates,
                    losses=self.losses, losses1=self.losses1, norms=self.norms, pairs=self.pairs, pairs2=self.pairs2,
                    nonfinite=self.nonfinite)


def _tensors(episode: dict, device) -> list[Tensor]:
    return [torch.from_numpy(np.stack([episode[key]])).to(device) for key in TENSOR_KEYS]


def adapt(model: nn.Module, slices: Sequence[tuple[np.ndarray, np.ndarray]], own: int, adaptation_form="tt", *,
          seed: int, recipe: Recipe | None = None) -> Adaptation:
    """Adapt ``model`` (a ViMesaNet-IC) in place (module docstring).

    Args:
        model: the model holding the trained weights; it is left in evaluation mode, every parameter frozen, holding
            the weights of the last step (use :func:`use_weights` / :func:`restore`).
        slices: the class's support slices of one support scan, ``[(image [H, W], mask [H, W])]``, in the protocol's
            order, with an empty mask only for the adapted slice itself.
        own: the index of the adapted support slice in ``slices``.
        adaptation_form: a form name of :data:`~vimesanet.adaptation.forms.FORMS` or an
            :class:`~vimesanet.adaptation.forms.AdaptationForm`.
        seed: the adaptation seed (:func:`~vimesanet.adaptation.seeds.adaptation_seed` of the support key).
        recipe: optimisation and episode settings (default: the released models').
    """
    spec = form(adaptation_form)
    recipe = Recipe() if recipe is None else recipe
    if not 0 <= int(own) < len(slices):
        raise ValueError(f"own {own} is not an index of the {len(slices)} support slices")
    model.requires_grad_(False)
    named = [(n, p) for n, p in model.named_parameters() if n.startswith(recipe.prefixes)]
    if not named:
        raise ValueError(f"the model has no parameters under {recipe.prefixes}")
    names, params = [n for n, _ in named], [p for _, p in named]
    result = Adaptation(form=spec, seed=int(seed), seed2=None, names=names,
                        kept={n: p.detach().clone() for n, p in named})
    if not spec.adapts:
        model.eval()
        return result
    device = params[0].device
    for p in params:
        p.requires_grad_(True)
    optimizer = torch.optim.AdamW([dict(params=params, lr=spec.lr)], lr=spec.lr, betas=recipe.betas, eps=recipe.eps,
                                  weight_decay=recipe.weight_decay)
    ema = [p.detach().clone() for p in params]
    decay, rate = float(spec.ema_decay), round(1.0 - float(spec.ema_decay), 12)
    w = float(spec.second_weight)
    seed2 = second_seed(seed) if spec.view is not None else None
    result.seed2 = seed2
    torch.manual_seed(int(seed))
    model.train()
    try:
        for step in range(spec.steps):
            first = cross_episode(slices, own, seed, step, recipe.episodes)
            result.pairs.append(first["pair"])
            s, sm, q, qm = _tensors(first, device)
            g2, loss2 = None, None
            if spec.view is not None:
                second = second_episode(slices, own, spec.view, seed2, step, recipe.episodes)
                result.pairs2.append(second["pair"])
                s2, sm2, q2, qm2 = _tensors(second, device)
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(drop_seed(seed2, step))
                    with torch.enable_grad():
                        loss2 = passes_loss(model.forward_passes(s2, sm2, q2), qm2, recipe.first_pass_weight)
                        g2 = torch.autograd.grad(loss2, params, allow_unused=True)
                loss2 = loss2.detach()
            with torch.enable_grad():
                loss1 = passes_loss(model.forward_passes(s, sm, q), qm, recipe.first_pass_weight)
            optimizer.zero_grad(set_to_none=True)
            loss1.backward()
            if g2 is not None and w != 0.0:
                with torch.no_grad():
                    for p, g in zip(params, g2, strict=True):
                        if p.grad is not None and g is not None:
                            p.grad.add_(g, alpha=w)
                        if p.grad is not None:
                            p.grad.div_(1.0 + w)
                loss = (loss1.detach() + w * loss2) / (1.0 + w)
            else:
                loss = loss1
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), recipe.clip, error_if_nonfinite=False)
            value, norm_value = float(loss.detach().float()), float(torch.as_tensor(norm).detach().float())
            result.losses.append(value)
            result.losses1.append(float(loss1.detach().float()))
            if not math.isfinite(value):
                result.nonfinite = dict(step=step, what="loss")
                break
            result.norms.append(norm_value)
            if not math.isfinite(norm_value):
                result.nonfinite = dict(step=step, what="gradient norm")
                break
            optimizer.step()
            with torch.no_grad():
                for a, p in zip(ema, params, strict=True):
                    a.mul_(decay).add_(p.detach(), alpha=rate)
            done = step + 1
            if done == spec.split or done == spec.steps:
                result.states[done] = dict(last={n: p.detach().clone() for n, p in zip(names, params, strict=True)},
                                           ema={n: a.detach().clone() for n, a in zip(names, ema, strict=True)})
    finally:
        optimizer.zero_grad(set_to_none=True)
        model.eval()
        model.requires_grad_(False)
    return result


@torch.no_grad()
def use_weights(model: nn.Module, weights: dict[str, Tensor]) -> None:
    """Load ``weights`` (name -> tensor) into the model's parameters of those names."""
    params = dict(model.named_parameters())
    for name, tensor in weights.items():
        params[name].copy_(tensor)


def restore(model: nn.Module, adaptation: Adaptation) -> None:
    """Put the trained weights back (evaluation mode, every parameter frozen)."""
    use_weights(model, adaptation.kept)
    model.eval()
    model.requires_grad_(False)


@contextmanager
def adapted(model: nn.Module, adaptation: Adaptation, read: ReadPoint | None = None):
    """Within the block the model holds the weights of a read point; the trained weights are restored on exit."""
    try:
        use_weights(model, adaptation.weights(read))
        model.eval()
        yield model
    finally:
        restore(model, adaptation)
