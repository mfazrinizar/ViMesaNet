# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Seeds of test-time support adaptation.

Every random draw of an adaptation derives from the support slice itself, so an adaptation is a pure function of the
weights, the protocol's support slices and the salt:

- the support key: SHA-256 over the shape and float32 bytes of the support image ``[1, H, W]``, then of its mask;
- the seed: the first 8 hex digits of SHA-256 of ``f"{key}|{tag}"``, with ``tag = SEED_TAG`` (salt 0) or
  ``f"{SEED_TAG}|draw{salt}"`` (salt > 0: a further independent draw of the same adaptation);
- the second episode's seed ``seed2 = derived(seed, "episode2")`` and its stochastic-depth seed at step ``t``
  ``derived(seed2, f"drop{t}")``.

Within an episode ``e`` (= the step index), each kind of draw has its own generator ``RandomState([seed, stream, e])``
(:data:`STREAMS`). The support key depends on every bit of the normalised slice; see
:mod:`vimesanet.data.normalize` for why the normalisation fixes its summation order.
"""
from __future__ import annotations

import hashlib

import numpy as np

SEED_TAG = "newxs:100:3e-4"
SECOND_TAG = "episode2"
STREAMS = dict(augment=3, gin=5, coins=6, pair=7, shift=9, scale=21, signal=22)


def support_key(image: np.ndarray, mask: np.ndarray) -> str:
    """SHA-256 over (shape, float32 bytes) of the support image and then its mask (each ``[1, H, W]``)."""
    digest = hashlib.sha256()
    for array in (image, mask):
        array = np.ascontiguousarray(array, dtype=np.float32)
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def hashed_seed(text: str) -> int:
    """A 32-bit seed: the first 8 hex digits of SHA-256 of ``text``."""
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)


def seed_tag(salt: int = 0) -> str:
    if isinstance(salt, bool) or not isinstance(salt, int) or salt < 0:
        raise ValueError(f"salt must be an integer >= 0, not {salt!r}")
    return SEED_TAG if salt == 0 else f"{SEED_TAG}|draw{salt}"


def adaptation_seed(key: str, salt: int = 0) -> int:
    """The adaptation seed of a support key under a salt."""
    return hashed_seed(f"{key}|{seed_tag(salt)}")


def derived_seed(seed: int, tag: str) -> int:
    return hashed_seed(f"{int(seed)}|{tag}")


def second_seed(seed: int) -> int:
    """The second episode's seed (never the seed itself)."""
    seed2 = derived_seed(seed, SECOND_TAG)
    return seed2 if seed2 != int(seed) else derived_seed(seed, SECOND_TAG + "|1")


def drop_seed(seed2: int, step: int) -> int:
    """The stochastic-depth seed of the second episode at a step."""
    return derived_seed(seed2, f"drop{int(step)}")


def generator(seed: int, stream: str, episode: int) -> np.random.RandomState:
    """``RandomState([seed, STREAMS[stream], episode])``."""
    return np.random.RandomState([int(seed), STREAMS[stream], int(episode)])
