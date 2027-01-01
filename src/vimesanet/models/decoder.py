# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""DetailFPN: a feature-pyramid decoder with the stem's stride-2 and stride-1 skips and a full-resolution head."""
from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..layers.conv import group_count


def _conv_gn_gelu(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, kernel_size=3, padding=1, bias=False),
                         nn.GroupNorm(group_count(cout), cout), nn.GELU())


class DetailFPNDecoder(nn.Module):
    """Segmentation decoder over four backbone levels.

    FPN: lateral 1x1 projections to ``decoder_dim``, top-down bilinear addition, a 3x3 refinement per level and a
    3x3 fusion of the four levels at the stride-4 size. Head: upsample to the stem's stride-2 map, concatenate it, a
    3x3 stage to ``head_widths[0]``; upsample to the output size, concatenate the stride-1 map (if any), a 3x3 stage
    to ``head_widths[1]``; a 1x1 classifier. Each 3x3 stage is convolution, GroupNorm and GELU.
    """

    def __init__(self, in_channels: Sequence[int], *, stride2_channels: int, stride1_channels: int = 0,
                 decoder_dim: int = 96, head_widths: Sequence[int] = (48, 24), num_classes: int = 1) -> None:
        super().__init__()
        if len(in_channels) != 4:
            raise ValueError("the decoder takes four backbone levels")
        if stride2_channels < 1:
            raise ValueError("the decoder needs the stem's stride-2 map")
        if len(head_widths) != 2:
            raise ValueError("head_widths gives the widths of the two upsampling stages")
        self.lateral = nn.ModuleList(nn.Conv2d(c, decoder_dim, kernel_size=1, bias=False) for c in in_channels)
        self.refine = nn.ModuleList(_conv_gn_gelu(decoder_dim, decoder_dim) for _ in in_channels)
        self.fuse = _conv_gn_gelu(4 * decoder_dim, decoder_dim)
        w1, w2 = head_widths
        self.up1 = _conv_gn_gelu(decoder_dim + stride2_channels, w1)
        self.stride1_channels = int(stride1_channels)
        self.up2 = _conv_gn_gelu(w1 + self.stride1_channels, w2)
        self.classifier = nn.Conv2d(w2, num_classes, kernel_size=1)

    def forward(self, stride2: Tensor, features: Sequence[Tensor], *, output_size: tuple[int, int],
                stride1: Tensor | None = None) -> Tensor:
        if len(features) != 4:
            raise ValueError("the decoder takes four backbone levels")
        pyramid: list[Tensor] = [features[0]] * 4
        top_down: Tensor | None = None
        for index in reversed(range(4)):
            lateral = self.lateral[index](features[index])
            if top_down is not None:
                lateral = lateral + F.interpolate(top_down, size=lateral.shape[-2:], mode="bilinear",
                                                  align_corners=False)
            top_down = self.refine[index](lateral)
            pyramid[index] = top_down
        target_size = pyramid[0].shape[-2:]
        fused = self.fuse(torch.cat([
            level if level.shape[-2:] == target_size
            else F.interpolate(level, size=target_size, mode="bilinear", align_corners=False)
            for level in pyramid], dim=1))
        x = F.interpolate(fused, size=stride2.shape[-2:], mode="bilinear", align_corners=False)
        x = self.up1(torch.cat((x, stride2), dim=1))
        x = F.interpolate(x, size=output_size, mode="bilinear", align_corners=False)
        if self.stride1_channels:
            if stride1 is None or stride1.shape[1] != self.stride1_channels:
                raise ValueError("the decoder needs the stem's stride-1 map")
            x = torch.cat((x, stride1), dim=1)
        return self.classifier(self.up2(x))
