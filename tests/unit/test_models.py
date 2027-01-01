# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
from __future__ import annotations

import copy

import pytest
import torch

from vimesanet.layers import ConvSwiGLU, DropPath, SwiGLU
from vimesanet.models import (
    ViMesa,
    ViMesaBlock,
    ViMesaNet,
    ViMesaNetIC,
    build_from_config,
    build_model,
    list_models,
    set_mesa_backend,
)
from vimesanet.models.backbone import PolyphaseStage, StrideOneDownsample, batch_to_space, space_to_batch
from vimesanet.ops.scan import COLUMN_PAIR, ROW_PAIR

TINY = dict(channels=(8, 16, 24, 32), depths=(1, 2, 3, 2), heads=2, head_dim=4, value_dims=(4, 8, 8))


def tiny_ic(seed: int = 0, **overrides) -> ViMesaNetIC:
    torch.manual_seed(seed)
    backbone = dict(TINY, in_channels=1, stride1_channels=8, drop_path_rate=0.1, output_stride=16)
    return build_model("vimesanet_s_ic", backbone=backbone, train_size=64, decoder_dim=16, head_widths=(8, 8),
                       read_value_dim=8, label_dim=4, **overrides)


def episode(batch: int = 2, size: int = 64, shots: int | None = None, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    lead = (batch,) if shots is None else (batch, shots)
    support = torch.randn(*lead, 1, size, size, generator=g)
    mask = (torch.rand(*lead, 1, size, size, generator=g) > 0.6).float()
    query = torch.randn(batch, 1, size, size, generator=g)
    return support, mask, query


def test_registered_models_have_the_released_sizes():
    sizes = {"vimesanet_t": (5_396_680, 161), "vimesanet_s": (15_912_156, 233), "vimesanet_b": (34_993_680, 305),
             "vimesanet_s_ic": (17_140_357, 307)}
    assert list_models() == sorted(sizes)
    for name, (parameters, tensors) in sizes.items():
        model = build_model(name)
        assert (sum(p.numel() for p in model.parameters()), len(model.state_dict())) == (parameters, tensors)


def test_backbone_blocks_follow_the_configuration():
    backbone = ViMesaNet(**TINY)
    blocks = [m for m in backbone.modules() if isinstance(m, ViMesaBlock)]
    assert len(blocks) == (TINY["depths"][1] - 1) + TINY["depths"][2] + TINY["depths"][3]
    assert [b.directions for b in backbone.stage3] == [ROW_PAIR, COLUMN_PAIR, ROW_PAIR]
    assert [b.value_dim for b in blocks] == [4, 8, 8, 8, 8, 8]
    assert all(isinstance(b.ffn, ConvSwiGLU) for b in blocks)
    assert all(type(b.ffn) is SwiGLU for b in ViMesaNet(**TINY, conv_ffn=False).modules() if isinstance(b, ViMesaBlock))
    rates = [m.drop_prob for m in backbone.modules() if isinstance(m, DropPath) and m.drop_prob > 0]
    assert rates == sorted(rates) and max(rates) == pytest.approx(0.1)


def test_backbone_shapes_at_both_output_strides():
    x = torch.randn(2, 3, 64, 96)
    for output_stride, last in ((32, (2, 3)), (16, (4, 6))):
        pyramid = ViMesaNet(**TINY, output_stride=output_stride).eval().forward_pyramid(x)
        assert pyramid.stride1 is None and pyramid.stride2.shape == (2, 8, 32, 48)
        assert [tuple(f.shape[-2:]) for f in pyramid.stages] == [(16, 24), (8, 12), (4, 6), last]
    with pytest.raises(ValueError):
        ViMesaNet(**TINY)(torch.randn(1, 3, 48, 64))


def test_space_to_batch_round_trip():
    x = torch.randn(3, 5, 8, 6)
    y = space_to_batch(x)
    assert torch.equal(y[1 * 3 + 2], x[2, :, 0::2, 1::2]) and torch.equal(batch_to_space(y), x)


def test_output_stride_16_keeps_the_stride_32_stage_on_its_even_phase():
    torch.manual_seed(0)
    coarse = ViMesaNet(**TINY).double().eval()
    torch.manual_seed(0)
    dense = ViMesaNet(**TINY, output_stride=16).double().eval()
    assert isinstance(dense.downsample3, StrideOneDownsample) and isinstance(dense.stage4, PolyphaseStage)
    assert all(m.phases == 4 for m in dense.stage4.modules() if isinstance(m, DropPath))
    assert torch.equal(torch.cat([p.flatten() for p in coarse.parameters()]),
                       torch.cat([p.flatten() for p in dense.parameters()]))
    x = torch.randn(2, 3, 64, 64, dtype=torch.float64)
    torch.testing.assert_close(dense(x)[3][..., ::2, ::2], coarse(x)[3], rtol=1e-12, atol=1e-12)


def test_vimesa_rejects_unknown_direction_pairs():
    with pytest.raises(ValueError):
        ViMesa(2, 4, directions=("forward", "column"))


def test_ic_passes_and_cached_evaluation_agree():
    model = tiny_ic().double().eval()
    support, mask, query = (t.double() for t in episode())
    passes = model.forward_passes(support, mask, query)
    assert len(passes) == 2 and all(p.shape == (2, 1, 64, 64) for p in passes)
    cached = model.forward_cached_passes(model.encode_support(support[:1], mask[:1]), query[:1])
    joint = model.forward_passes(support[:1], mask[:1], query[:1])
    for a, b in zip(cached, joint, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-9, atol=1e-9)
    assert torch.equal(model(support, mask, query), passes[-1])


def test_shared_support_is_encoded_once_and_several_shots_are_read():
    model = tiny_ic().double().eval()
    support, mask, query = (t.double() for t in episode(batch=1, shots=3))
    cache = model.encode_support(support, mask)
    assert (cache.batch, cache.shots) == (1, 3)
    assert cache.states[4]["w"].shape == (1, 2, 8, model.key_dims[3])
    queries = torch.randn(5, 1, 64, 64, dtype=torch.float64)
    expanded = model.forward_passes(support.expand(5, -1, -1, -1, -1), mask.expand(5, -1, -1, -1, -1), queries)
    torch.testing.assert_close(model.forward_cached(cache, queries), expanded[-1], rtol=1e-9, atol=1e-9)
    with pytest.raises(ValueError):
        model.forward_passes(torch.randn(2, 1, 64, 64), torch.zeros(2, 1, 64, 64), torch.randn(3, 1, 64, 64))


def test_ic_options_and_training_mode():
    support, mask, query = episode()
    assert len(tiny_ic(passes=1)(support, mask, query).shape) == 4
    assert len(tiny_ic(passes=3).train().forward_passes(support, mask, query)) == 3
    single = tiny_ic(loo_alpha=None).eval()
    assert torch.isfinite(single(support, mask, query)).all()
    model = tiny_ic().train()
    loss = sum(p.square().mean() for p in model.forward_passes(support, mask, query))
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_seeded_builds_are_reproducible_and_configs_rebuild_the_model():
    a, b = tiny_ic(seed=5), tiny_ic(seed=5)
    assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values(), strict=True))
    rebuilt = build_from_config(a.config)
    assert {k: v.shape for k, v in rebuilt.state_dict().items()} == {k: v.shape for k, v in a.state_dict().items()}
    assert isinstance(build_from_config(build_model("vimesanet_t").config), ViMesaNet)


def test_chunked_backend_matches_scan_backend():
    model = tiny_ic().double().eval()
    chunked = copy.deepcopy(model)
    assert set_mesa_backend(chunked, "chunked", 8) == 6
    support, mask, query = (t.double() for t in episode())
    for a, b in zip(chunked.forward_passes(support, mask, query), model.forward_passes(support, mask, query),
                    strict=True):
        torch.testing.assert_close(a, b, rtol=1e-8, atol=1e-8)
