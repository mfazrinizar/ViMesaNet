# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""ViMesaNet: the hierarchical backbone family built from ViMesaBlocks (ViMesaNet-T, -S and -B).

Layout (strides 4, 8, 16, 32):

- a convolutional stem: 3x3 stride-2 convolution, GroupNorm, GELU, one convolutional residual block, 3x3 stride-2
  convolution; it also exposes its stride-2 map and, optionally, a stride-1 branch (3x3 convolution, GroupNorm,
  GELU) for dense decoders;
- stage 1: convolutional residual blocks only;
- stage 2: one convolutional block, then ViMesaBlocks; stages 3 and 4: ViMesaBlocks only. Within a stage the
  ViMesaBlocks alternate between the row pair and the column pair of scan directions;
- downsampling between stages: RMSNorm and a 2x2 stride-2 convolution.

Stochastic depth rises linearly over all stage blocks. With ``output_stride=16`` the last downsampling keeps the
stage-3 resolution and stage 4 runs on the four polyphase sub-grids of its input (space-to-batch), so every stage-4
token computes on the grid the stage was trained on while the map handed on is at stride 16; parameters and
state-dict keys are unchanged.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import torch
from torch import Tensor, nn

from ..layers.conv import ConvLocalBlock, group_count
from ..layers.droppath import DropPath
from ..layers.norms import RMSNorm
from ..ops.scan import COLUMN_PAIR, ROW_PAIR
from .block import ViMesaBlock

PHASES = ((0, 0), (0, 1), (1, 0), (1, 1))      # phase-major order of the space-to-batch rows
OUTPUT_STRIDES = (32, 16)

# The released family (ImageNet-1k pretraining); ``value_dims`` are those of stages 2, 3 and 4.
CONFIGS: dict[str, dict] = {
    "t": dict(channels=(48, 96, 192, 384), depths=(2, 2, 4, 2), heads=4, drop_path_rate=0.1),
    "s": dict(channels=(72, 144, 288, 576), depths=(2, 2, 8, 2), heads=6, drop_path_rate=0.2),
    "b": dict(channels=(96, 192, 384, 768), depths=(2, 2, 12, 2), heads=8, drop_path_rate=0.3),
}


class Pyramid(NamedTuple):
    """Backbone outputs: the stem's stride-1 (or None) and stride-2 maps, and the four stage maps."""

    stride1: Tensor | None
    stride2: Tensor
    stages: tuple[Tensor, Tensor, Tensor, Tensor]


def space_to_batch(x: Tensor) -> Tensor:
    """``[B, C, H, W]`` (H, W even) to ``[4B, C, H/2, W/2]``; row ``k * B + b`` holds ``x[b, :, p::2, q::2]``,
    ``(p, q) = PHASES[k]``."""
    if x.dim() != 4 or x.shape[-2] % 2 or x.shape[-1] % 2:
        raise ValueError(f"space_to_batch takes [B, C, H, W] with H and W even, not {tuple(x.shape)}")
    batch, channels, height, width = x.shape
    h, w = height // 2, width // 2
    return x.reshape(batch, channels, h, 2, w, 2).permute(3, 5, 0, 1, 2, 4).reshape(4 * batch, channels, h, w)


def batch_to_space(y: Tensor) -> Tensor:
    """Inverse of :func:`space_to_batch`."""
    if y.dim() != 4 or y.shape[0] % 4:
        raise ValueError(f"batch_to_space takes [4B, C, h, w], not {tuple(y.shape)}")
    rows, channels, h, w = y.shape
    batch = rows // 4
    return y.reshape(2, 2, batch, channels, h, w).permute(2, 3, 4, 0, 5, 1).reshape(batch, channels, 2 * h, 2 * w)


class ConvStem(nn.Module):
    """Stride-4 convolutional stem; returns the stride-4 map, the stride-2 map and the stride-1 branch (or None)."""

    def __init__(self, in_channels: int, out_channels: int, *, stride1_channels: int = 0, blocks: int = 1) -> None:
        super().__init__()
        self.stride1 = None
        if stride1_channels > 0:
            self.stride1 = nn.Sequential(
                nn.Conv2d(in_channels, stride1_channels, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(group_count(stride1_channels), stride1_channels), nn.GELU())
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(group_count(out_channels), out_channels)
        self.act = nn.GELU()
        self.blocks = nn.Sequential(*[ConvLocalBlock(out_channels) for _ in range(int(blocks))])
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=True)
        self.stride2_channels = int(out_channels)
        self.stride1_channels = int(stride1_channels)

    def forward(self, x: Tensor, *, with_stride1: bool = True) -> tuple[Tensor, Tensor, Tensor | None]:
        stride1 = self.stride1(x) if with_stride1 and self.stride1 is not None else None
        stride2 = self.blocks(self.act(self.norm1(self.conv1(x))))
        return self.conv2(stride2), stride2, stride1


class Downsample(nn.Module):
    """RMSNorm over channels, then a 2x2 stride-2 convolution."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.norm = RMSNorm(in_channels)
        self.projection = nn.Conv2d(in_channels, out_channels, kernel_size=2, stride=2, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        x = self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return self.projection(x)


class StrideOneDownsample(Downsample):
    """:class:`Downsample` at stride 1: the 2x2 convolution applied at every position of the normed map, padded by
    replication of the last row and column, so the output keeps the input's size. Phase ``(p, q)`` of the output is
    the stride-2 convolution of the map shifted by ``(p, q)``; phase ``(0, 0)`` is the stride-2 output itself."""

    def forward(self, x: Tensor) -> Tensor:
        x = self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        height, width = x.shape[-2:]
        if height % 2 or width % 2:
            raise ValueError(f"the stride-1 downsample takes an even H x W, not {height} x {width}")
        padded = torch.cat([x, x[..., -1:, :]], dim=-2)
        padded = torch.cat([padded, padded[..., :, -1:]], dim=-1)
        shifted = torch.cat([padded[..., p:p + height, q:q + width] for p, q in PHASES[1:]], dim=0)
        first = self.projection(x)
        rest = self.projection(shifted).chunk(len(PHASES) - 1, dim=0)
        return batch_to_space(torch.cat([first, *rest], dim=0))


class PolyphaseStage(nn.Sequential):
    """A stage run on the four polyphase sub-grids of its input, stacked along the batch, then interleaved back."""

    def forward(self, x: Tensor) -> Tensor:
        return batch_to_space(super().forward(space_to_batch(x)))


class ViMesaNet(nn.Module):
    """The ViMesaNet backbone (module docstring).

    Args:
        channels, depths: widths and block counts of the four stages (stage 1 and 2 need at least one block).
        heads, head_dim: Mesa heads of every ViMesaBlock and their key width.
        value_dims: value width per head of the ViMesaBlocks of stages 2, 3 and 4.
        conv_ffn: ConvSwiGLU feed-forward networks in the ViMesaBlocks.
        cg_steps: conjugate-gradient iterations of every Mesa solve.
        in_channels: input channels.
        stride1_channels: width of the stem's stride-1 branch (0: no branch).
        drop_path_rate: final stochastic-depth rate.
        output_stride: 32, or 16 (module docstring).
        gamma_init, lambda_min, lambda_init, layer_scale: ViMesaBlock settings.
    """

    def __init__(self, *, channels: Sequence[int], depths: Sequence[int], heads: int, head_dim: int = 16,
                 value_dims: Sequence[int] = (16, 64, 64), conv_ffn: bool = True, cg_steps: int = 3,
                 in_channels: int = 3, stride1_channels: int = 0, drop_path_rate: float = 0.1,
                 output_stride: int = 32, gamma_init: float = 0.5, lambda_min: float = 0.25,
                 lambda_init: float = 1.0, layer_scale: float = 0.1) -> None:
        super().__init__()
        if len(channels) != 4 or len(depths) != 4:
            raise ValueError("the hierarchy has four stages")
        if depths[0] < 1 or depths[1] < 1:
            raise ValueError("stages 1 and 2 need at least one block")
        if len(value_dims) != 3:
            raise ValueError("value_dims gives the value width of stages 2, 3 and 4")
        if output_stride not in OUTPUT_STRIDES:
            raise ValueError(f"output_stride must be one of {OUTPUT_STRIDES}")
        if not 0.0 <= drop_path_rate < 1.0:
            raise ValueError("drop_path_rate must lie in [0, 1)")
        self.config = dict(channels=[int(c) for c in channels], depths=[int(d) for d in depths], heads=int(heads),
                           head_dim=int(head_dim), value_dims=[int(v) for v in value_dims], conv_ffn=bool(conv_ffn),
                           cg_steps=int(cg_steps), in_channels=int(in_channels),
                           stride1_channels=int(stride1_channels), drop_path_rate=float(drop_path_rate),
                           output_stride=int(output_stride), gamma_init=float(gamma_init),
                           lambda_min=float(lambda_min), lambda_init=float(lambda_init),
                           layer_scale=float(layer_scale))
        self.channels = tuple(self.config["channels"])
        self.depths = tuple(self.config["depths"])
        self.output_stride = int(output_stride)
        self.reductions = (4, 8, 16, self.output_stride)

        total = sum(self.depths)
        rates = iter([float(drop_path_rate) * i / max(total - 1, 1) for i in range(total)])
        stage_value_dims = (None, *self.config["value_dims"])

        def conv_block(dim: int) -> nn.Module:
            return ConvLocalBlock(dim, drop_path=next(rates))

        def mesa_block(stage: int, index: int) -> nn.Module:
            return ViMesaBlock(self.channels[stage], heads=heads, head_dim=head_dim, value_dim=stage_value_dims[stage],
                               directions=ROW_PAIR if index % 2 == 0 else COLUMN_PAIR, cg_steps=cg_steps,
                               gamma_init=gamma_init, lambda_min=lambda_min, lambda_init=lambda_init,
                               layer_scale=layer_scale, conv_ffn=conv_ffn, drop_path=next(rates))

        self.stem = ConvStem(in_channels, self.channels[0], stride1_channels=stride1_channels)
        self.stage1 = nn.Sequential(*[conv_block(self.channels[0]) for _ in range(self.depths[0])])
        self.downsample1 = Downsample(self.channels[0], self.channels[1])
        self.stage2 = nn.Sequential(conv_block(self.channels[1]),
                                    *[mesa_block(1, i) for i in range(self.depths[1] - 1)])
        self.downsample2 = Downsample(self.channels[1], self.channels[2])
        self.stage3 = nn.Sequential(*[mesa_block(2, i) for i in range(self.depths[2])])
        if self.output_stride == 16:
            self.downsample3 = StrideOneDownsample(self.channels[2], self.channels[3])
            self.stage4 = PolyphaseStage(*[mesa_block(3, i) for i in range(self.depths[3])])
            for module in self.stage4.modules():
                if isinstance(module, DropPath):
                    module.phases = len(PHASES)
        else:
            self.downsample3 = Downsample(self.channels[2], self.channels[3])
            self.stage4 = nn.Sequential(*[mesa_block(3, i) for i in range(self.depths[3])])

    @property
    def stride1_channels(self) -> int:
        return self.stem.stride1_channels

    @property
    def stride2_channels(self) -> int:
        return self.stem.stride2_channels

    def stage_modules(self) -> tuple[tuple[nn.Module | None, nn.Module], ...]:
        """``(downsample or None, stage)`` for stages 1-4."""
        return ((None, self.stage1), (self.downsample1, self.stage2), (self.downsample2, self.stage3),
                (self.downsample3, self.stage4))

    def check_input(self, x: Tensor) -> None:
        if x.ndim != 4 or x.shape[1] != self.config["in_channels"]:
            raise ValueError(f"input must be [B, {self.config['in_channels']}, H, W], not {tuple(x.shape)}")
        if x.shape[-2] % 32 or x.shape[-1] % 32:
            raise ValueError("input height and width must be divisible by 32")

    def forward_pyramid(self, x: Tensor) -> Pyramid:
        """The stem's stride-1 and stride-2 maps and the four stage maps."""
        self.check_input(x)
        y, stride2, stride1 = self.stem(x)
        stages = []
        for down, stage in self.stage_modules():
            y = stage(y if down is None else down(y))
            stages.append(y)
        return Pyramid(stride1, stride2, tuple(stages))

    def forward(self, x: Tensor) -> list[Tensor]:
        """The four stage maps ``[B, C_s, H / r_s, W / r_s]`` (strides :attr:`reductions`)."""
        return list(self.forward_pyramid(x).stages)


def vimesanet(size: str, **overrides) -> ViMesaNet:
    """ViMesaNet-T, -S or -B (``size`` ``t``, ``s`` or ``b``) in its ImageNet-1k configuration, with overrides."""
    key = size.lower()
    if key not in CONFIGS:
        raise ValueError(f"size must be one of {sorted(CONFIGS)}, not {size!r}")
    return ViMesaNet(**dict(CONFIGS[key], **overrides))
