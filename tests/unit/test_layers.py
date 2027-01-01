# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
from __future__ import annotations

import torch

from vimesanet.layers import ConvLocalBlock, ConvSwiGLU, DropPath, HeadRMSNorm, RMSNorm, SwiGLU, group_count


def test_rms_norms_have_unit_rms():
    x = 5 * torch.randn(3, 7, 16, dtype=torch.float64)
    torch.testing.assert_close(RMSNorm(16).double()(x).pow(2).mean(-1), torch.ones(3, 7, dtype=torch.float64),
                               rtol=1e-5, atol=1e-5)
    y = HeadRMSNorm(7, 16).double()(x)
    torch.testing.assert_close(y.pow(2).mean(-1), torch.ones(3, 7, dtype=torch.float64), rtol=1e-5, atol=1e-5)


def test_conv_swiglu_starts_as_swiglu_without_drawing_random_numbers():
    torch.manual_seed(0)
    plain = SwiGLU(12)
    after_plain = torch.get_rng_state()
    torch.manual_seed(0)
    conv = ConvSwiGLU(12)
    assert torch.equal(torch.get_rng_state(), after_plain)
    assert torch.equal(conv.in_proj.weight, plain.in_proj.weight) and not conv.local.weight.any()
    x = torch.randn(2, 5, 6, 12)
    torch.testing.assert_close(conv(x), plain(x))
    assert sorted(conv.state_dict()) == ["in_proj.weight", "local.weight", "out_proj.weight"]


def test_drop_path_is_identity_in_evaluation_and_shares_masks_across_phases():
    x = torch.ones(8, 3, 2, 2)
    drop = DropPath(0.5).eval()
    assert drop(x) is x
    tied = DropPath(0.5, phases=4).train()
    torch.manual_seed(1)
    y = tied(x)
    kept = (y[:, 0, 0, 0] > 0).reshape(4, 2)
    assert (kept == kept[0]).all()                       # each sample's four phase rows share one draw
    torch.manual_seed(1)
    plain = DropPath(0.5).train()(torch.ones(2, 3, 2, 2))
    assert torch.equal(y[:2], plain)                     # the draw of the stage at full resolution


def test_conv_local_block_and_group_count():
    assert [group_count(c) for c in (24, 72, 6, 3, 2)] == [8, 8, 2, 1, 1]
    block = ConvLocalBlock(16)
    assert block(torch.randn(2, 16, 8, 8)).shape == (2, 16, 8, 8)
