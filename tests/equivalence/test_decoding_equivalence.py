# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""The decision rules reproduce the reference readers on fixed synthetic slices: every rounded GES term, the EET and
GES thresholds and the fallbacks (no external inputs)."""
from __future__ import annotations

import inputs

from vimesanet.evaluation import decoding as D


def test_against_golden(golden):
    expected = golden["decoding"]
    images, logits = inputs.decoding_cases()
    terms, eet, ges, fell_back = [], [], [], []
    for L32, x in zip(logits, images, strict=True):
        stored = D.stored_logits(L32)
        edges = D.edge_map(x)
        terms.append([None if (t := D.terms(stored, edges, tau)) is None else [round(t[0], 5), round(t[1], 6)]
                      for tau in D.GES_TAUS])
        eet.append(D.eet_threshold(stored, x))
        t, fell = D.ges_threshold(stored, x)
        ges.append(t)
        fell_back.append(fell)
    assert terms == expected["terms"]
    assert eet == expected["eet"] and ges == expected["ges"] and fell_back == expected["fell_back"]
    assert any(fell_back) and len(set(ges)) > 3
