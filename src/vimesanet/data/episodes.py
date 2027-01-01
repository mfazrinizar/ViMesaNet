# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""The self-supervised training episodes of ViMesaNet-IC.

An episode is a (support, query) pair of augmented slices from the fold's training scans with a supervoxel as the
pseudo-label: the support mask is the supervoxel's cross-section on the support slice, the target its cross-section on
the query slice. Episode ``e`` is a pure function of the data, the supervoxels, the seed and ``e``: every kind of draw
has its own generator ``RandomState([seed, stream, e])`` (:data:`STREAMS`).

One episode, in order:

1. sampler (CoW's supervoxel sampler; generator ``sampler``): after one draw for the pseudo-label source, a training
   scan uniformly; a supervoxel uniformly among the scan's ids, drawn again until its admissible slices number at
   least two (in the order of a Python set difference, as CoW's sampler takes them), cut into runs of consecutive
   slices (runs of one dropped; no run: a new scan); a run and a start in it (not its last entry) uniformly; kept when
   the supervoxel covers at least ``min_size`` (200) pixels on the start slice or the next, else a new supervoxel;
2. span coin (generator ``span``, heads below ``span_probability``): heads, the query slice uniformly among the run's
   other entries whose pair with the start passes the size rule (a span pair); tails, the next slice (an adjacent
   pair); then the pair swapped with probability 1/2;
3. augmentation (:mod:`vimesanet.data.augment`): the support's draw, then the query's, from the sampler's generator;
4. absence coin (generator ``absence``, heads below ``absence_probability``): heads, the query is replaced by an
   absent slice of the same scan, through the query's own augmentation draw, with an empty target. A second draw
   chooses the end band (below ``extent_share``) or the far slices: the end band holds the slices beyond the first or
   the last slice of the supervoxel's z-extent whose relative distance from it (slice gap / (depth - 1)) lies in
   ``(extent_guard, absence_distance)``; the far slices those at ``absence_distance`` or more; a third draw picks the
   slice. An empty end band falls back on the far slices (``empty_band="far"``) or keeps the episode as drawn
   (``"present"``, strict Setting 2); without any candidate the episode is kept as drawn;
5. cross-scan coin (generator ``cross_scan``, present episodes only, heads below ``cross_scan_share``): a kept
   cross-scan pair (:mod:`vimesanet.data.cross_scan`) and a side uniformly; the support slice uniformly among the
   slices holding at least ``min_size`` pixels of its supervoxel; the query the partner supervoxel's slice nearest to
   the mapped height, accepted within 2 slices and at ``min_size`` pixels, else the support slice is drawn again (at
   most 9 draws in all, then the same-scan episode); both slices go through the episode's two augmentation draws;
6. GIN-IPA (:mod:`vimesanet.data.gin_ipa`): both views computed from generator ``gin`` (support first), each side's
   kept when its coin from generator ``gin_coins`` is below ``gin_ipa_probability``. Masks are never changed.

Expected shares: absent ``q``, cross-scan ``(1 - q) c``, span ``(1 - q)(1 - c) p``, adjacent ``(1 - q)(1 - c)(1 - p)``.

Settings. ``admissible`` (scan -> slices) restricts every draw to the admissible training slices of Setting 2 (the
supervoxels' slices, the span choices, the absent slices and the cross-scan slices); a draw that reaches an excluded
slice raises.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
import torch

from .augment import SABS_AUG, draw_augmentation, transform_with_label
from .cross_scan import cross_scan_pairs, mapped_height
from .gin_ipa import GinIpaSettings, coins, episode_views, with_views

STREAMS = dict(sampler=3, gin=5, gin_coins=6, absence=7, span=9, cross_scan=11)
KINDS = ("absent", "cross", "span", "adjacent")
MIN_SIZE = 200
MAX_HOPS = 100_000
EMPTY_BAND = ("far", "present")


@dataclass(frozen=True)
class EpisodeSettings:
    """The episode stream's settings (module docstring); the defaults are the released models'."""

    absence_probability: float = 0.3
    absence_distance: float = 0.25
    extent_share: float = 1.0
    extent_guard: float = 0.04
    empty_band: str = "far"
    span_probability: float = 0.5
    cross_scan_share: float = 0.5
    gin_ipa_probability: float = 0.5
    gin: GinIpaSettings = field(default_factory=GinIpaSettings)
    augmentation: dict = field(default_factory=lambda: dict(SABS_AUG), hash=False)
    min_size: int = MIN_SIZE
    cross_scan_draws: int = 9
    cross_scan_window: float = 2.0

    def __post_init__(self) -> None:
        for name in ("absence_probability", "extent_share", "span_probability", "cross_scan_share",
                     "gin_ipa_probability"):
            value = getattr(self, name)
            if not (isinstance(value, (int, float)) and math.isfinite(value) and 0.0 <= value <= 1.0):
                raise ValueError(f"{name} must be in [0, 1], not {value!r}")
        if not 0.0 < self.absence_distance <= 1.0:
            raise ValueError("absence_distance must be in (0, 1]")
        if self.extent_share > 0 and not 0.0 <= self.extent_guard < self.absence_distance:
            raise ValueError("extent_guard must be in [0, absence_distance)")
        if self.empty_band not in EMPTY_BAND:
            raise ValueError(f"empty_band must be one of {EMPTY_BAND}")
        if self.min_size < 1 or self.cross_scan_draws < 1:
            raise ValueError("min_size and cross_scan_draws must be positive")

    def record(self) -> dict:
        out = {k: getattr(self, k) for k in ("absence_probability", "absence_distance", "extent_share", "extent_guard",
                                             "empty_band", "span_probability", "cross_scan_share",
                                             "gin_ipa_probability", "min_size", "cross_scan_draws",
                                             "cross_scan_window")}
        return dict(out, gin=dict(vars(self.gin)), augmentation=self.augmentation)


def generator(seed: int, stream: str, episode: int) -> np.random.RandomState:
    """``RandomState([seed, STREAMS[stream], episode])``."""
    return np.random.RandomState([int(seed), STREAMS[stream], int(episode)])


def heads(rng: np.random.RandomState, probability: float) -> bool:
    """A coin: the generator's next draw below ``probability``."""
    return bool(rng.random_sample() < probability)


def runs_of(slices: list[int]) -> list[list[int]]:
    """The runs of consecutive indices in the given order; runs shorter than two are dropped."""
    runs: list[list[int]] = []
    for i, z in enumerate(slices):
        if runs and slices[i - 1] + 1 == z:
            runs[-1].append(z)
        else:
            runs.append([z])
    return [run for run in runs if len(run) >= 2]


def sampler_order(slices: np.ndarray, excluded: np.ndarray) -> list[int]:
    """A supervoxel's admissible slices in the order CoW's sampler takes them: the iteration order of the Python set
    difference of its slices and the excluded ones."""
    held = np.asarray(slices, dtype=np.int64)
    return [int(z) for z in list(set(held) - set(np.intersect1d(held, np.asarray(excluded, dtype=np.int64))))]


class ScanSupervoxels:
    """One training scan's supervoxels: the ids (0 is background), per-slice pixel counts ``[Z, max id + 1]``, each
    id's admissible slices in sampler order and their runs, and the admissible slices."""

    def __init__(self, scan: str, volume: np.ndarray, min_size: int, excluded: Iterable[int] = ()) -> None:
        volume = np.asarray(volume)
        if volume.ndim != 3 or volume.min() < 0:
            raise ValueError(f"scan {scan}: supervoxels must be a non-negative [Z, H, W] volume")
        top = int(volume.max())
        self.scan = str(scan)
        self.volume = volume.astype(np.uint16 if top < 2 ** 16 else np.int32)
        values = np.unique(self.volume)
        if values[0] != 0:
            raise ValueError(f"scan {scan}: no background label 0")
        self.ids = [int(v) for v in values[1:]]
        if not self.ids:
            raise ValueError(f"scan {scan}: no supervoxel")
        depth = int(self.volume.shape[0])
        self.excluded = sorted({int(z) for z in excluded})
        if any(not 0 <= z < depth for z in self.excluded):
            raise ValueError(f"scan {scan}: excluded slices outside [0, {depth})")
        self.admissible = frozenset(range(depth)) - frozenset(self.excluded)
        operand = np.asarray(self.excluded, dtype=np.int64)
        self.counts = np.stack([np.bincount(z.ravel(), minlength=top + 1) for z in self.volume])
        self.order: dict[int, list[int]] = {}
        self.runs: dict[int, list[list[int]]] = {}
        self.pairs = 0
        for cls in self.ids:
            order = sampler_order(np.flatnonzero(self.counts[:, cls] > 0), operand)
            self.order[cls] = order
            self.runs[cls] = runs_of(order) if len(order) >= 2 else []
            self.pairs += sum(max(self.counts[z, cls], self.counts[z + 1, cls]) >= min_size
                              for run in self.runs[cls] for z in run[:-1])

    @property
    def depth(self) -> int:
        return int(self.volume.shape[0])

    def drawable(self, min_size: int) -> set[int]:
        """The ids the sampler can draw: a run holding a pair with at least ``min_size`` pixels on either slice."""
        return {cls for cls in self.ids
                if any(max(int(self.counts[z, cls]), int(self.counts[z + 1, cls])) >= min_size
                       for run in self.runs[cls] for z in run[:-1])}

    def extent(self, cls: int) -> np.ndarray:
        """The slices holding a pixel of supervoxel ``cls``."""
        return np.flatnonzero(self.counts[:, [cls]].sum(axis=1) > 0)

    def slices_with(self, cls: int, least: int) -> list[int]:
        """The admissible slices holding at least ``least`` pixels of supervoxel ``cls``."""
        return [int(z) for z in np.flatnonzero(self.counts[:, cls] >= least) if int(z) in self.admissible]


def far_slices(depth: int, extent: np.ndarray, distance: float, admissible: Iterable[int]) -> np.ndarray:
    """The admissible slices whose relative distance from every slice of ``extent`` is at least ``distance``."""
    held = np.asarray(extent, dtype=np.int64)
    slices = np.arange(depth, dtype=np.int64)
    gaps = np.abs(slices[:, None] - held[None, :]).min(axis=1) / max(depth - 1, 1)
    keep = (gaps >= distance) & np.isin(slices, np.fromiter(admissible, dtype=np.int64))
    return slices[keep]


def band_slices(depth: int, extent: np.ndarray, guard: float, distance: float, admissible: Iterable[int]) -> np.ndarray:
    """The admissible slices below the extent's first or above its last slice at a relative distance in
    ``(guard, distance)``."""
    held = np.asarray(extent, dtype=np.int64)
    slices = np.arange(depth, dtype=np.int64)
    gaps = np.abs(slices[:, None] - held[None, :]).min(axis=1) / max(depth - 1, 1)
    keep = (gaps > guard) & (gaps < distance) & ((slices < held.min()) | (slices > held.max()))
    keep &= np.isin(slices, np.fromiter(admissible, dtype=np.int64))
    return slices[keep]


class Side(NamedTuple):
    """One direction of a cross-scan pair: the support's scan and supervoxel, the query's, the support slices with at
    least ``min_size`` pixels, and for each accepted one its query slice."""

    support_scan: str
    support_id: int
    query_scan: str
    query_id: int
    slices: tuple
    query_of: dict


class EpisodeStream(torch.utils.data.Dataset):
    """The episodes of one training run (module docstring), indexed ``0 .. n_episodes - 1``.

    Args:
        images: training scan id -> ``[Z, H, W]`` float32 slices as the model reads them.
        supervoxels: scan id -> supervoxel volume (cropped to the images' size).
        seed: the run's seed.
        n_episodes: steps times the batch size.
        modality: ``"MR"`` or ``"CT"`` (the cross-scan pairs' body rule).
        settings: :class:`EpisodeSettings`.
        excluded: Setting 2's excluded slices per scan (none in Setting 1).
    """

    def __init__(self, images: Mapping[str, np.ndarray], supervoxels: Mapping[str, np.ndarray], *, seed: int,
                 n_episodes: int, modality: str, settings: EpisodeSettings | None = None,
                 excluded: Mapping[str, Iterable[int]] | None = None) -> None:
        self.settings = settings or EpisodeSettings()
        self.seed, self.n_episodes, self.modality = int(seed), int(n_episodes), modality
        self.scan_ids = sorted((str(s) for s in images), key=int)
        missing = [s for s in self.scan_ids if s not in supervoxels]
        if missing:
            raise ValueError(f"no supervoxels for the training scans {missing}")
        self.images = {s: np.asarray(images[s]) for s in self.scan_ids}
        self.setting2 = excluded is not None
        excluded = excluded or {}
        self.scans: dict[str, ScanSupervoxels] = {}
        for scan in self.scan_ids:
            depth, height, width = self.images[scan].shape
            volume = np.asarray(supervoxels[scan])
            if volume.shape[0] != depth or volume.shape[1] < height or volume.shape[2] < width:
                raise ValueError(f"scan {scan}: supervoxels {volume.shape} do not cover {(depth, height, width)}")
            self.scans[scan] = ScanSupervoxels(scan, volume[:, :height, :width], self.settings.min_size,
                                               excluded.get(scan, ()))
        empty = [s for s, scan in self.scans.items() if scan.pairs == 0]
        if empty:
            raise ValueError(f"training scans {empty} offer no admissible pair of >= {self.settings.min_size} px")
        self.pairs: list[dict] = []
        self.sides: list[tuple[Side, Side]] = []
        if self.settings.cross_scan_share > 0:
            self.pairs = cross_scan_pairs(
                self.images, {s: self.scans[s].volume for s in self.scan_ids}, modality,
                {s: self.scans[s].drawable(self.settings.min_size) for s in self.scan_ids},
                admissible={s: self.scans[s].admissible for s in self.scan_ids} if self.setting2 else None)
            if not self.pairs:
                raise ValueError("the training scans hold no cross-scan pair")
            self.sides = [(self._side(pair, 0), self._side(pair, 1)) for pair in self.pairs]

    def __len__(self) -> int:
        return self.n_episodes

    def __getitem__(self, index) -> dict:
        return self.episode(int(index))

    # ------------------------------------------------------------------ the draws
    def _side(self, pair: Mapping, side: int) -> Side:
        support, query = (("a", "s"), ("b", "t")) if side == 0 else (("b", "t"), ("a", "s"))
        s_scan, s_id, q_scan, q_id = pair[support[0]], int(pair[support[1]]), pair[query[0]], int(pair[query[1]])
        depth_s, depth_q = self.scans[s_scan].depth, self.scans[q_scan].depth
        slices = self.scans[s_scan].slices_with(s_id, self.settings.min_size)
        partner = self.scans[q_scan].slices_with(q_id, 1)
        counts = self.scans[q_scan].counts[:, q_id]
        query_of = {}
        for z in slices:
            height = mapped_height(z, depth_s, depth_q, pair["scale"], pair["shift"], forward=side == 0)
            if not partner:
                continue
            nearest = min(partner, key=lambda zq: (abs(zq - height), zq))
            close = abs(nearest - height) <= self.settings.cross_scan_window
            if close and int(counts[nearest]) >= self.settings.min_size:
                query_of[int(z)] = int(nearest)
        return Side(s_scan, s_id, q_scan, q_id, tuple(slices), query_of)

    def sample(self, rng: np.random.RandomState) -> tuple[str, int, int]:
        """The sampler (module docstring, 1): ``(scan, supervoxel, start)``; the pair is ``(start, start + 1)``."""
        hops = 0
        while True:
            scan_id = self.scan_ids[rng.randint(len(self.scan_ids))]
            scan = self.scans[scan_id]
            size, restart = 0, False
            while size < self.settings.min_size:
                count = 1
                while count < 2:
                    hops += 1
                    if hops > MAX_HOPS:
                        raise RuntimeError(f"no supervoxel episode after {MAX_HOPS} draws")
                    cls = scan.ids[rng.randint(len(scan.ids))]
                    count = len(scan.order[cls])
                runs = scan.runs[cls]
                if not runs:
                    restart = True
                    break
                run = runs[rng.randint(len(runs))]
                start = run[:-1][rng.randint(len(run) - 1)]
                size = max(int(scan.counts[start, cls]), int(scan.counts[start + 1, cls]))
            if not restart:
                return scan_id, cls, start

    def _span_query(self, scan: ScanSupervoxels, cls: int, start: int, rng: np.random.RandomState) -> int:
        runs = [run for run in scan.runs[cls] if start in run]
        if len(runs) != 1 or start == runs[0][-1]:
            raise RuntimeError(f"start {start} of supervoxel {cls} is not a non-final entry of one run")
        held, least = int(scan.counts[start, cls]), self.settings.min_size
        others = [int(z) for z in runs[0] if z != start and max(held, int(scan.counts[z, cls])) >= least]
        return others[rng.randint(len(others))]

    def pair(self, rng: np.random.RandomState, scan_id: str, cls: int, start: int,
             index: int) -> tuple[tuple[int, int], bool]:
        """The span coin and the pair (module docstring, 2): ``((support z, query z), span)``."""
        span = heads(generator(self.seed, "span", index), self.settings.span_probability)
        query = self._span_query(self.scans[scan_id], cls, start, rng) if span else start + 1
        pair = (int(start), int(query))
        if rng.random_sample() > 0.5:
            pair = pair[::-1]
        return pair, span

    def _absent_slice(self, scan: ScanSupervoxels, cls: int, index: int) -> int | None:
        """The absence coin and the absent slice (module docstring, 4); ``None`` for a present episode, -1 when the
        coin is heads but the episode stays present."""
        settings = self.settings
        if settings.absence_probability <= 0:
            return None
        coin = generator(self.seed, "absence", index)
        if not heads(coin, settings.absence_probability):
            return None
        extent = scan.extent(cls)
        far = far_slices(scan.depth, extent, settings.absence_distance, scan.admissible)
        if settings.extent_share > 0:
            band = band_slices(scan.depth, extent, settings.extent_guard, settings.absence_distance, scan.admissible)
            wants_band = heads(coin, settings.extent_share)
            if wants_band and band.size:
                chosen = band
            elif far.size:
                chosen = far
                if wants_band and settings.empty_band == "present":
                    return -1
            else:
                return -1
        elif far.size:
            chosen = far
        else:
            return -1
        z = int(chosen[coin.randint(chosen.size)])
        if scan.counts[z, cls]:
            raise RuntimeError(f"episode {index}: slice {z} of scan {scan.scan} holds supervoxel {cls}")
        return z

    def _cross(self, index: int) -> tuple[Side, int, int] | None:
        """The cross-scan coin and its slices (module docstring, 5); ``None`` for a same-scan episode."""
        settings = self.settings
        if settings.cross_scan_share <= 0:
            return None
        rng = generator(self.seed, "cross_scan", index)
        if not heads(rng, settings.cross_scan_share):
            return None
        pair = int(rng.randint(len(self.sides)))
        side = self.sides[pair][int(rng.randint(2))]
        if not side.slices:
            return None
        for _ in range(settings.cross_scan_draws):
            z = side.slices[rng.randint(len(side.slices))]
            if z in side.query_of:
                return side, int(z), side.query_of[z]
        return None

    def _check(self, scan_id: str, *zs: int) -> None:
        bad = [z for z in zs if z not in self.scans[scan_id].admissible]
        if bad:
            raise RuntimeError(f"an episode drew the excluded slice(s) {bad} of scan {scan_id}")

    def plan(self, index: int) -> dict:
        """What episode ``index`` holds, before any image: its kind, the support's and the query's (scan, slice,
        supervoxel) and the two augmentation draws."""
        if not 0 <= index < self.n_episodes:
            raise IndexError(f"episode {index} outside [0, {self.n_episodes})")
        rng = generator(self.seed, "sampler", index)
        rng.random_sample()
        scan_id, cls, start = self.sample(rng)
        (support_z, query_z), span = self.pair(rng, scan_id, cls, start, index)
        self._check(scan_id, support_z, query_z)
        shape = self.images[scan_id].shape[1:] + (2,)
        draws = [draw_augmentation(self.settings.augmentation, shape, rng) for _ in range(2)]
        support, query = (scan_id, support_z, cls), (scan_id, query_z, cls)
        absent = self._absent_slice(self.scans[scan_id], cls, index)
        if absent is not None and absent >= 0:
            self._check(scan_id, absent)
            kind, query = "absent", (scan_id, absent, None)
        else:
            cross = None if absent is not None else self._cross(index)
            if cross is not None:
                side, z_support, z_query = cross
                self._check(side.support_scan, z_support)
                self._check(side.query_scan, z_query)
                kind = "cross"
                support = (side.support_scan, z_support, side.support_id)
                query = (side.query_scan, z_query, side.query_id)
            else:
                kind = "span" if span else "adjacent"
        return dict(kind=kind, support=support, query=query, draws=draws)

    def _view(self, role: tuple, draw) -> tuple[np.ndarray, np.ndarray]:
        scan_id, z, cls = role
        image = np.array(self.images[scan_id][z], dtype=np.float32)
        mask = np.zeros_like(image) if cls is None else (self.scans[scan_id].volume[z] == cls).astype(np.float32)
        out, label = transform_with_label(np.stack([image, mask], axis=-1), draw)
        return np.ascontiguousarray(np.transpose(out, (2, 0, 1))), (label[..., 0] == 1).astype(np.float32)[None]

    def episode(self, index: int) -> dict:
        """Episode ``index``: ``support_img``, ``support_mask``, ``query_img``, ``query_mask`` (``[1, H, W]``
        float32), its ``kind`` (an index into :data:`KINDS`) and ``index``."""
        plan = self.plan(index)
        out: dict = dict(index=index, kind=KINDS.index(plan["kind"]))
        out["support_img"], out["support_mask"] = self._view(plan["support"], plan["draws"][0])
        out["query_img"], out["query_mask"] = self._view(plan["query"], plan["draws"][1])
        if plan["kind"] == "absent" and out["query_mask"].any():
            raise RuntimeError(f"episode {index}: an absent query holds foreground")
        if self.settings.gin_ipa_probability > 0:
            views = episode_views(out, generator(self.seed, "gin", index), self.settings.gin)
            out = with_views(out, views, coins(generator(self.seed, "gin_coins", index),
                                               self.settings.gin_ipa_probability))
        return out

    def kinds(self, count: int) -> dict[str, int]:
        """How many of the first ``count`` episodes are of each kind (no image is made)."""
        found = [self.plan(i)["kind"] for i in range(min(int(count), self.n_episodes))]
        return {kind: found.count(kind) for kind in KINDS}


def collate(episodes: list[dict]) -> dict[str, torch.Tensor]:
    """A batch of episodes as tensors ``[B, 1, H, W]`` (and ``index``, ``kind`` ``[B]``)."""
    out = {key: torch.from_numpy(np.stack([e[key] for e in episodes]))
           for key in ("support_img", "support_mask", "query_img", "query_mask")}
    out["index"] = torch.tensor([e["index"] for e in episodes], dtype=torch.int64)
    out["kind"] = torch.tensor([e["kind"] for e in episodes], dtype=torch.int64)
    return out
