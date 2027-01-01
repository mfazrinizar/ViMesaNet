# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""ViMesaNet-IC: in-context few-shot segmentation with a ridge-regression support read at every stage.

Structure. A ViMesaNet backbone, a :class:`~vimesanet.models.decoder.DetailFPNDecoder` and one
:class:`~vimesanet.models.support_read.RidgeSupportRead` per stage, built in that order. Support and query slices run
through the same backbone. At the end of every stage the support's feature map, labelled by its mask's area fraction
pooled to the stage grid, forms the stage's fixed-size ridge state, and the read of that state at the query's tokens
is added to the query's feature map, so the next stage and the decoder see the conditioned map. The support stream
itself is not conditioned, so its states do not depend on the query and are computed once per support set
(:meth:`ViMesaNetIC.encode_support`).

Leave-one-out weighting. Each stage's support state is re-weighted once by the exact leave-one-out residuals of its
tokens (:meth:`RidgeSupportRead.leave_one_out_state`).

Transductive passes. After the first pass, the query's confident tokens enter every stage's state: with
``p = sigmoid(logits)`` of the previous pass (no gradient) pooled to the stage grid, the query's pre-read tokens with
``p >= threshold`` or ``p <= 1 - threshold`` are added to the sums with their pooled probability as label, per query
sample (a low-rank update; the read costs the same). The next pass reads the updated states at every stage; it reuses
the query's stage-1 features (no read precedes them) and recomputes stages 2-4 and the decoder. Each round's state
is the support's plus the previous pass's tokens. The prediction is the last pass.

Calls. :meth:`forward_passes` is the training path: support and query in one batch through the backbone, every
pass's logits returned. :meth:`encode_support` and :meth:`forward_cached_passes` are the evaluation path: the support
is encoded once (a support of batch 1 serves every query) and any number of queries read it. In training mode every
query keeps its own copy of a shared support, so stochastic depth draws per query.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .backbone import ViMesaNet
from .decoder import DetailFPNDecoder
from .support_read import RidgeSupportRead, key_dims


@dataclass
class SupportCache:
    """Per-stage support states of :meth:`ViMesaNetIC.encode_support`.

    ``states[s]`` holds the stage's ridge weights ``w`` and its FP64 sums ``kk`` and ``g``; ``batch`` 1 means one
    support set shared by every query; ``size`` is the support's ``(H, W)``.
    """

    states: dict[int, dict[str, Tensor]]
    shots: int
    batch: int
    size: tuple[int, int]


class ViMesaNetIC(nn.Module):
    """ViMesaNet-IC (module docstring).

    Args:
        backbone: the ViMesaNet trunk (built first, so a seeded build draws trunk, decoder, then reads).
        train_size: training slice size; sets the read key widths (:func:`key_dims`).
        read_heads, read_value_dim, label_dim: read layout.
        key_dim_cap, tokens_per_key: constants of the key-width rule.
        read_layer_scale: initial gain of every read branch.
        lambda_min, lambda_init: the read prior's floor and initial value.
        decoder_dim, head_widths: decoder widths.
        passes: forward passes (1: no transductive round).
        threshold: confidence threshold of the transductive selection, in (0.5, 1).
        loo_alpha, loo_clip, loo_normalise: leave-one-out weighting (``loo_alpha=None`` switches it off).
    """

    def __init__(self, backbone: ViMesaNet, *, train_size: int = 256, read_heads: int = 2, read_value_dim: int = 64,
                 label_dim: int = 16, key_dim_cap: int = 64, tokens_per_key: int = 4, read_layer_scale: float = 0.1,
                 lambda_min: float = 0.25, lambda_init: float = 1.0, decoder_dim: int = 96,
                 head_widths: tuple[int, int] = (48, 24), passes: int = 2, threshold: float = 0.8,
                 loo_alpha: float | None = 1.0, loo_clip: float = 3.0, loo_normalise: bool = True) -> None:
        super().__init__()
        if passes < 1:
            raise ValueError("passes must be at least 1")
        if not 0.5 < threshold < 1.0:
            raise ValueError("threshold must lie in (0.5, 1)")
        if backbone.stride2_channels < 1:
            raise ValueError("the backbone needs the convolutional stem")
        self.backbone = backbone
        self.decoder = DetailFPNDecoder(backbone.channels, stride2_channels=backbone.stride2_channels,
                                        stride1_channels=backbone.stride1_channels, decoder_dim=decoder_dim,
                                        head_widths=tuple(head_widths))
        trunk_reductions = (4, 8, 16, 32)          # the key widths follow the trunk's own grids
        self.key_dims = key_dims(backbone.channels, train_size=train_size, reductions=trunk_reductions,
                                 cap=key_dim_cap, tokens_per_key=tokens_per_key)
        self.reads = nn.ModuleList(
            RidgeSupportRead(width, heads=read_heads, key_dim=dim, value_dim=read_value_dim, label_dim=label_dim,
                             layer_scale=read_layer_scale, lambda_min=lambda_min, lambda_init=lambda_init)
            for width, dim in zip(backbone.channels, self.key_dims, strict=True))
        self.passes, self.threshold = int(passes), float(threshold)
        self.background_threshold = round(1.0 - self.threshold, 12)
        self.loo = None if loo_alpha is None else dict(alpha=float(loo_alpha), clip=float(loo_clip),
                                                        normalise=bool(loo_normalise))
        self.config = dict(backbone=dict(backbone.config), train_size=int(train_size), read_heads=int(read_heads),
                           read_value_dim=int(read_value_dim), label_dim=int(label_dim), key_dim_cap=int(key_dim_cap),
                           tokens_per_key=int(tokens_per_key), read_layer_scale=float(read_layer_scale),
                           lambda_min=float(lambda_min), lambda_init=float(lambda_init),
                           decoder_dim=int(decoder_dim), head_widths=[int(w) for w in head_widths],
                           passes=self.passes, threshold=self.threshold,
                           loo_alpha=None if loo_alpha is None else float(loo_alpha), loo_clip=float(loo_clip),
                           loo_normalise=bool(loo_normalise))

    @property
    def in_channels(self) -> int:
        return self.backbone.config["in_channels"]

    # ------------------------------------------------------------------ the support
    def _prepare_support(self, support: Tensor, support_mask: Tensor, batch: int | None) -> tuple[Tensor, Tensor, int]:
        """Support ``[B, C, H, W]`` or ``[B, K, C, H, W]`` and masks ``[B, 1, H, W]`` or ``[B, K, 1, H, W]`` to
        ``[B' * K, C, H, W]``, ``[B' * K, 1, H, W]`` and ``K``. A support shared by every query (batch 1, or expanded
        with stride 0) is kept once in evaluation and copied per query in training."""
        if support.ndim == 4 and support_mask.ndim == 4:
            support, support_mask = support.unsqueeze(1), support_mask.unsqueeze(1)
        if support.ndim != 5 or support_mask.ndim != 5:
            raise ValueError("support must be [B, C, H, W] or [B, K, C, H, W], with masks [B, 1, H, W] or "
                             "[B, K, 1, H, W]")
        if support_mask.shape != (*support.shape[:2], 1, *support.shape[-2:]):
            raise ValueError("support_mask must match the support: [B, K, 1, H, W]")
        if support.shape[1] < 1:
            raise ValueError("a support needs at least one slice")
        self.backbone.check_input(support[:, 0])
        rows, shots = support.shape[:2]
        if batch is not None and rows not in (1, batch):
            raise ValueError("the support batch must be 1 (shared) or the query batch")
        shared = rows == 1 or (support.stride(0) == 0 and support_mask.stride(0) == 0)
        if shared and not self.training:
            support, support_mask = support[:1], support_mask[:1]
        elif shared and batch is not None and rows == 1 < batch:
            support = support.expand(batch, -1, -1, -1, -1)
            support_mask = support_mask.expand(batch, -1, -1, -1, -1)
        return support.flatten(0, 1), support_mask.flatten(0, 1), int(shots)

    def _support_state(self, number: int, features: Tensor, masks: Tensor, shots: int) -> dict[str, Tensor]:
        """The stage's state from support features ``[B * K, C, h, w]`` and masks ``[B * K, 1, H, W]``."""
        read = self.reads[number - 1]
        rows, width, height, breadth = features.shape
        batch, tokens = rows // shots, height * breadth
        support = features.reshape(batch, shots, width, tokens).permute(0, 1, 3, 2).reshape(
            batch, shots * tokens, width)
        labels = F.adaptive_avg_pool2d(masks.to(features.dtype), (height, breadth)).reshape(batch, shots * tokens)
        if self.loo is None:
            kk, g, dtype = read.sums(support, labels)
            w = read.solve(kk, g, dtype)
        else:
            kk, g, w = read.leave_one_out_state(support, labels, **self.loo)
        return dict(w=w, kk=kk, g=g)

    def encode_support(self, support: Tensor, support_mask: Tensor) -> SupportCache:
        """Every stage's support state; computed once per support set."""
        support, masks, shots = self._prepare_support(support, support_mask, None)
        size = (int(support.shape[-2]), int(support.shape[-1]))
        states: dict[int, dict[str, Tensor]] = {}
        x, _, _ = self.backbone.stem(support, with_stride1=False)
        for number, (down, stage) in enumerate(self.backbone.stage_modules(), start=1):
            x = stage(x if down is None else down(x))
            states[number] = self._support_state(number, x, masks, shots)
        return SupportCache(states=states, shots=shots, batch=support.shape[0] // shots, size=size)

    # ------------------------------------------------------------------ the query
    def _increment(self, number: int, w: Tensor, features: Tensor) -> Tensor:
        """The read branch's increment ``[B, C, h, w]`` of query features ``[B, C, h, w]``."""
        read = self.reads[number - 1]
        batch, width, height, breadth = features.shape
        raw = read.read(w, features.flatten(2).transpose(1, 2))
        return read.inject(raw).transpose(1, 2).reshape(batch, width, height, breadth)

    def _selection(self, sure: Tensor) -> Tensor:
        chosen = (sure >= self.threshold) | (sure <= self.background_threshold)
        return chosen.to(sure.dtype)

    def _transductive_state(self, number: int, state: dict[str, Tensor], pre: Tensor,
                            prob: Tensor) -> dict[str, Tensor]:
        """The stage's state with the previous pass's confident query tokens added, per query sample."""
        read = self.reads[number - 1]
        batch, _, height, breadth = pre.shape
        pooled = F.adaptive_avg_pool2d(prob.to(pre.dtype), (height, breadth)).reshape(batch, height * breadth)
        chosen = self._selection(pooled.detach())
        kk, g, w = read.add_tokens(state["kk"], state["g"], pre.flatten(2).transpose(1, 2), pooled, chosen)
        return dict(w=w, kk=kk, g=g)

    def _next_pass(self, states: dict[int, dict[str, Tensor]], pre: dict[int, Tensor], stride2: Tensor,
                   stride1: Tensor | None, previous: Tensor) -> tuple[Tensor, dict[int, Tensor]]:
        prob = torch.sigmoid(previous.detach())
        x, features, seen = None, [], {}
        for number, (down, stage) in enumerate(self.backbone.stage_modules(), start=1):
            fq = pre[1] if number == 1 else stage(down(x))          # stage 1 has no read in front of it
            seen[number] = fq
            state = self._transductive_state(number, states[number], pre[number], prob)
            x = fq + self._increment(number, state["w"], fq)
            features.append(x)
        logits = self.decoder(stride2, features, output_size=previous.shape[-2:], stride1=stride1)
        return logits, seen

    def _passes(self, states: dict[int, dict[str, Tensor]], pre: dict[int, Tensor], stride2: Tensor,
                stride1: Tensor | None, first: Tensor) -> list[Tensor]:
        passes = [first]
        for _ in range(self.passes - 1):
            logits, pre = self._next_pass(states, pre, stride2, stride1, passes[-1])
            passes.append(logits)
        return passes

    def forward_passes(self, support: Tensor, support_mask: Tensor, query: Tensor) -> list[Tensor]:
        """Training path: every pass's logits ``[B, 1, H, W]``, first to last."""
        self.backbone.check_input(query)
        support, masks, shots = self._prepare_support(support, support_mask, query.shape[0])
        if support.shape[-2:] != query.shape[-2:]:
            raise ValueError("forward_passes needs support and query of one size")
        rows = support.shape[0]
        x, stride2, stride1 = self.backbone.stem(torch.cat([support, query]))
        states, pre, features = {}, {}, []
        for number, (down, stage) in enumerate(self.backbone.stage_modules(), start=1):
            x = stage(x if down is None else down(x))
            fs, fq = x[:rows], x[rows:]
            states[number] = self._support_state(number, fs, masks, shots)
            pre[number] = fq
            out = fq + self._increment(number, states[number]["w"], fq)
            features.append(out)
            if number < 4:
                x = torch.cat([fs, out])
        stride2_q, stride1_q = stride2[rows:], None if stride1 is None else stride1[rows:]
        first = self.decoder(stride2_q, features, output_size=query.shape[-2:], stride1=stride1_q)
        return self._passes(states, pre, stride2_q, stride1_q, first)

    def forward_cached_passes(self, cache: SupportCache, query: Tensor) -> list[Tensor]:
        """Evaluation path: every pass's logits of ``query`` read from an encoded support."""
        self.backbone.check_input(query)
        if cache.batch not in (1, query.shape[0]):
            raise ValueError("the cache batch must be 1 (shared) or the query batch")
        x, stride2, stride1 = self.backbone.stem(query)
        pre, features = {}, []
        for number, (down, stage) in enumerate(self.backbone.stage_modules(), start=1):
            x = stage(x if down is None else down(x))
            pre[number] = x
            x = x + self._increment(number, cache.states[number]["w"], x)
            features.append(x)
        first = self.decoder(stride2, features, output_size=query.shape[-2:], stride1=stride1)
        return self._passes(cache.states, pre, stride2, stride1, first)

    def forward_cached(self, cache: SupportCache, query: Tensor) -> Tensor:
        """The prediction (last pass) of ``query`` from an encoded support."""
        return self.forward_cached_passes(cache, query)[-1]

    def forward(self, support: Tensor, support_mask: Tensor, query: Tensor) -> Tensor:
        """The prediction (last pass) ``[B, 1, H, W]``."""
        return self.forward_passes(support, support_mask, query)[-1]
