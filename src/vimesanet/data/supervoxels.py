# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# Modified from ADNet (https://github.com/sha168/ADNet). Licensed under the MIT License.
# ADNet's 3-D segmentation extends the Felzenszwalb segmentation of scikit-image
# (https://github.com/scikit-image/scikit-image). Copyright (c) 2009-2022 the scikit-image team. Licensed under
# the BSD 3-Clause License.
# ------------------------------------------------------------------------
"""Supervoxel pseudo-labels of the training scans.

Every training episode is labelled by a 3-D supervoxel: ADNet's supervoxels (Hansen et al., MedIA 2022), a 3-D
Felzenszwalb segmentation (scikit-image's graph algorithm extended to 13 voxel neighbours) of each prepared volume.

One scan (:func:`supervoxels_of`):

1. the prepared image rescaled to ``255 (x - min) / (max - min)`` in its stored dtype;
2. :func:`felzenszwalb_3d` with scale 1, sigma 0, minimum size ``min_size`` (5,000 voxels for CHAOST2 and SABS) and
   the voxel spacing ``(z, x, y)`` read from the NIfTI header as ITK prints it, to six significant digits
   (:func:`read_nifti`: CHAOST2's 7.7 mm, not its float32 value 7.69999981);
3. per slice the body mask (:func:`body_mask`: threshold 10, the largest 8-connected component, holes filled);
4. segment 0 renumbered ``max + 1``, every voxel outside the body set to 0 (background).

Strict Setting 2 (:func:`clean_supervoxels`). No excluded slice may enter the supervoxels of an admissible one: the
admissible slices of each scan are split into blocks of consecutive slices, each block is segmented on its own (with
its own rescale), its ids are shifted by the largest id of the blocks before it, and every excluded slice is 0. The
minimum size of a short block is scaled down with its length ``L`` (:func:`block_budget`):
``budget(L) = rho`` for ``L >= l0``, else ``min(rho, max(1, round_half_up(rho L / L*)))``, with the per-group constants
:data:`STRICT_RULES`. With no excluded slice the result is the full-volume segmentation.

Every scan of a prepared dataset, either form: :func:`build_supervoxels`.

Artefacts (:func:`save_supervoxels`, :func:`load_supervoxels`): a zip of ``manifest.json`` and one ``<scan id>.npy``
(int32 ``[Z, Y, X]``) per scan. The manifest holds every array's SHA-256 (of its dtype and shape as JSON, then its
bytes) and the data hash (:func:`data_sha256`), which compares directly with ADNet's released supervoxels
(:data:`ADNET_DATA_SHA256`). The file's own SHA-256 depends on the zip encoder and is not a reproducibility check; the
data hash is.

Reproducibility. The edges are ordered by ``numpy.argsort`` (its default kind); ties among equal costs follow NumPy's
sort kernel, which differs between NumPy's AVX2 and AVX-512 paths. The released supervoxels and ADNet's are those of the
AVX2 path: on a CPU with AVX-512, run the generation with those targets disabled before NumPy is imported
(``NPY_DISABLE_CPU_FEATURES``; :func:`avx512_features` lists them).
"""
from __future__ import annotations

import array
import gzip
import hashlib
import io
import json
import os
import struct
import zipfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np
from scipy import ndimage

MIN_SIZE = 5000
BODY_THRESHOLD = 10
ADNET_DATA_SHA256 = {
    "CHAOST2": "5040a32caad9556abfa68b5bff6c3ea299aa60f65e740b8fd90b75aa4a3f4d54",
    "SABS": "57bf5ee0dc195552d426fce9c055f1d1142267dacfd8aa9c693a531f2f6751da",
}
# (dataset, group) -> (l0, L*): blocks of at least l0 slices keep the full minimum size; L* sets the scaling below it
STRICT_RULES: dict[tuple[str, str], tuple[int, int | None]] = {
    ("CHAOST2", "lower"): (10, 8),
    ("CHAOST2", "upper"): (12, 19),
    ("SABS", "lower"): (48, 44),
    ("SABS", "upper"): (48, 28),
}
SCHEMA = "vimesanet-supervoxels/1"
MANIFEST = "manifest.json"
NAME_PREFIX = "superpix-MIDDLE_"
_ZIP_DATE = (1980, 1, 1, 0, 0, 0)
_CHUNK = 1 << 20
_NIFTI_TYPES = {2: "u1", 4: "i2", 8: "i4", 16: "f4", 64: "f8", 256: "i1", 512: "u2", 768: "u4", 1024: "i8", 1280: "u8"}


# ---------------------------------------------------------------------------------------------------------------------
# The 3-D Felzenszwalb segmentation

def _float32(value: float) -> float:
    """A double stored in a C float and read back (round to nearest)."""
    return struct.unpack("f", struct.pack("f", value))[0]


def _edge_blocks(height: int, width: int, depth: int) -> list[tuple[str, tuple, tuple]]:
    """The 13 edge directions in their order: the weight's name and the slices of the edge's first and second
    endpoints over an image ``[height, width, depth]`` (= ``[Z, Y, X]``)."""
    h, w, d, s = height, width, depth, slice
    a = s(None)
    return [
        ("w1", (a, s(1, None), a), (a, s(None, w - 1), a)),
        ("w1", (a, s(1, None), s(1, None)), (a, s(None, w - 1), s(None, d - 1))),
        ("w1", (a, a, s(1, None)), (a, a, s(None, d - 1))),
        ("w1", (a, s(1, None), s(None, d - 1)), (a, s(None, w - 1), s(1, None))),
        ("w3", (s(1, None), s(1, None), a), (s(None, h - 1), s(None, w - 1), a)),
        ("w4", (s(1, None), s(1, None), s(1, None)), (s(None, h - 1), s(None, w - 1), s(None, d - 1))),
        ("w3", (s(1, None), a, s(1, None)), (s(None, h - 1), a, s(None, d - 1))),
        ("w3", (s(1, None), s(None, w - 1), a), (s(None, h - 1), s(1, None), a)),
        ("w4", (s(1, None), s(None, w - 1), s(None, d - 1)), (s(None, h - 1), s(1, None), s(1, None))),
        ("w3", (s(1, None), a, s(None, d - 1)), (s(None, h - 1), a, s(1, None))),
        ("w4", (s(1, None), s(1, None), s(None, d - 1)), (s(None, h - 1), s(None, w - 1), s(1, None))),
        ("w4", (s(1, None), s(None, w - 1), s(1, None)), (s(None, h - 1), s(1, None), s(None, d - 1))),
        ("w2", (s(1, None), a, a), (s(None, h - 1), a, a)),
    ]


def felzenszwalb_3d(image: np.ndarray, scale: float = 1.0, sigma: float = 0.8, min_size: int = 20,
                    spacing: Sequence[float] = (1.0, 1.0, 1.0)) -> np.ndarray:
    """ADNet's 3-D Felzenszwalb segmentation of a ``[Z, Y, X]`` image: int64 labels ``0 .. K - 1`` numbered by their
    smallest voxel index.

    The graph joins each voxel to 13 neighbours, weighted by the anisotropy ``s = spacing[0] / spacing[1]``: in-plane
    edges 1, through-plane ``s^2``, through-plane with one in-plane step ``(1 + s^2) / 2`` and with two ``(2 + s^2) /
    3``; an edge costs ``sqrt(weight (difference)^2)``. Edges are visited in ``numpy.argsort`` order of their costs. A
    merge joins two segments when the edge costs less than both ``internal(r) + scale / 255 / size(r)`` (thresholds
    held in single precision), the joined root being the smaller index; then every edge joining two segments of which
    one is smaller than ``min_size`` merges them.
    """
    image = np.atleast_3d(np.asarray(image))
    if image.ndim != 3:
        raise ValueError(f"a 3-D image is needed, not {image.shape}")
    if not np.all(np.isfinite(image)):
        raise ValueError("the image holds non-finite values")
    image = np.asarray(image, dtype=np.float64)
    scale = float(scale) / 255.0
    spacing = np.ascontiguousarray(spacing, dtype=np.float64)
    sigmas = np.array([sigma, sigma, sigma], dtype=np.float64) / spacing
    image = ndimage.gaussian_filter(image, sigma=sigmas)
    height, width, depth = image.shape
    image = image[..., None]
    s = spacing[0] / spacing[1]
    weights = dict(w1=1.0, w2=s ** 2, w3=(np.sqrt(1 + s ** 2) / np.sqrt(2)) ** 2,
                   w4=(np.sqrt(2 + s ** 2) / np.sqrt(3)) ** 2)
    n = height * width * depth
    segments = np.arange(n, dtype=np.intp).reshape(height, width, depth)
    blocks = _edge_blocks(height, width, depth)
    offsets = np.concatenate([[0], np.cumsum([segments[first].size for _, first, _ in blocks])]).astype(np.int64)
    edges = int(offsets[-1])
    costs = np.empty(edges, dtype=np.float64)
    base, delta, rows, cols = [], [], [], []
    for index, (weight, first, second) in enumerate(blocks):
        costs[offsets[index]:offsets[index + 1]] = np.sqrt(
            weights[weight] * np.sum((image[first] - image[second]) ** 2, axis=-1)).ravel()
        a, b = segments[first], segments[second]
        base.append(int(a.flat[0]) if a.size else 0)
        delta.append(int(a.flat[0]) - int(b.flat[0]) if a.size else 0)
        rows.append(a.shape[1])
        cols.append(a.shape[2])
    base, delta, rows, cols = (np.asarray(v, dtype=np.int64) for v in (base, delta, rows, cols))
    order = np.argsort(costs)

    def endpoints(k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        block = np.searchsorted(offsets, k, side="right") - 1
        j = k - offsets[block]
        row_col = rows[block] * cols[block]
        iz = j // row_col
        rest = j - iz * row_col
        iy = rest // cols[block]
        ix = rest - iy * cols[block]
        first = base[block] + iz * (width * depth) + iy * depth + ix
        return first, first - delta[block]

    parent = array.array("q", range(n))
    size = array.array("q", bytes(8 * n))
    internal = array.array("d", bytes(8 * n))
    view, size_view = np.frombuffer(parent, dtype=np.int64), np.frombuffer(size, dtype=np.int64)
    size_view[:] = 1

    def flatten() -> None:
        while True:
            jumped = view[view]
            if np.array_equal(jumped, view):
                return
            view[:] = jumped

    # the merge pass; it ends at the first edge no threshold can reach (thresholds never exceed max internal + scale)
    max_internal = 0.0
    bound = _float32(max_internal + scale)
    position, done = 0, False
    while position < edges and not done:
        k = order[position:position + _CHUNK]
        first, second = endpoints(k)
        for a, b, c in zip(first.tolist(), second.tolist(), costs[k].tolist(), strict=True):
            if c >= bound:
                done = True
                break
            while parent[a] < a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            while parent[b] < b:
                parent[b] = parent[parent[b]]
                b = parent[b]
            if a == b:
                continue
            if c != 0.0:
                threshold = min(_float32(internal[a] + scale / size[a]), _float32(internal[b] + scale / size[b]))
                if not c < threshold:
                    continue
            if a < b:
                parent[b] = a
                size[a] += size[b]
                internal[a] = c
            else:
                parent[a] = b
                size[b] += size[a]
                internal[b] = c
            if c > max_internal:
                max_internal = c
                bound = _float32(max_internal + scale)
        position += _CHUNK
    del costs

    # the minimum-size pass; edges inside one segment or between two large segments cannot merge
    for position in range(0, edges, _CHUNK):
        first, second = endpoints(order[position:position + _CHUNK])
        flatten()
        ra, rb = view[first], view[second]
        keep = (ra != rb) & ((size_view[ra] < min_size) | (size_view[rb] < min_size))
        if not keep.any():
            continue
        for a, b in zip(first[keep].tolist(), second[keep].tolist(), strict=True):
            while parent[a] < a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            while parent[b] < b:
                parent[b] = parent[parent[b]]
                b = parent[b]
            if a == b:
                continue
            if size[a] < min_size or size[b] < min_size:
                if a < b:
                    parent[b] = a
                    size[a] += size[b]
                else:
                    parent[a] = b
                    size[b] += size[a]
    flatten()
    return np.unique(view, return_inverse=True)[1].reshape(height, width, depth)


def body_mask(image: np.ndarray, threshold: float = BODY_THRESHOLD) -> np.ndarray:
    """The body of one slice: pixels above ``threshold``, their largest 8-connected component, holes filled (an empty
    mask when no pixel passes)."""
    above = np.float32(np.asarray(image) > threshold)
    if above.max() < 0.999:
        return above
    labels = ndimage.label(above, structure=np.ones((3, 3), dtype=int))[0]
    largest = labels == np.argmax(np.bincount(labels.flat)[1:]) + 1
    return ndimage.binary_fill_holes(largest)


def supervoxels_of(image: np.ndarray, spacing_zxy: Sequence[float], *, min_size: int = MIN_SIZE,
                   body_threshold: float = BODY_THRESHOLD, sigma: float = 0.0, scale: float = 1.0) -> np.ndarray:
    """One scan's supervoxels (module docstring): int32 ``[Z, Y, X]``, 0 outside the body."""
    image = np.asarray(image)
    image = 255 * (image - image.min()) / np.ptp(image)
    segments = felzenszwalb_3d(image, scale=scale, sigma=sigma, min_size=min_size, spacing=tuple(spacing_zxy))
    body = np.zeros(segments.shape)
    for z in range(segments.shape[0]):
        body[z] = body_mask(image[z], body_threshold)
    segments = np.array(segments, copy=True)
    segments[segments == 0] = segments.max() + 1
    segments = np.int32(segments)
    segments[body == 0] = 0
    return segments


# ---------------------------------------------------------------------------------------------------------------------
# Strict Setting 2: supervoxels of the admissible slices

def blocks_of(depth: int, excluded: Iterable[int]) -> list[tuple[int, int]]:
    """The maximal runs ``[start, stop)`` of consecutive admissible slices of a scan of ``depth`` slices."""
    gone = {int(z) for z in excluded}
    if any(not 0 <= z < depth for z in gone):
        raise ValueError(f"excluded slices {sorted(gone)} outside [0, {depth})")
    out, start = [], None
    for z in range(depth + 1):
        if z < depth and z not in gone:
            start = z if start is None else start
        elif start is not None:
            out.append((start, z))
            start = None
    return out


def block_budget(length: int, rho: int, l_star: int | None, l0: int) -> int:
    """The minimum size of a block of ``length`` slices (module docstring); ``l_star`` None keeps ``rho`` (no block
    may then be shorter than ``l0``)."""
    length, rho, l0 = int(length), int(rho), int(l0)
    if length < 1 or rho < 1 or l0 < 1:
        raise ValueError("length, rho and l0 must be positive")
    if length >= l0:
        return rho
    if l_star is None:
        raise ValueError(f"a block of {length} slices is shorter than l0 = {l0} and the rule has no L*")
    l_star = int(l_star)
    return min(rho, max(1, (2 * rho * length + l_star) // (2 * l_star)))


def clean_supervoxels(image: np.ndarray, spacing_zxy: Sequence[float], excluded: Iterable[int], *,
                      min_size: int = MIN_SIZE, rule: tuple[int, int | None] | None = None,
                      body_threshold: float = BODY_THRESHOLD) -> tuple[np.ndarray, dict]:
    """One scan's strict supervoxels (module docstring): ``(int32 [Z, Y, X], record)``. ``rule`` is ``(l0, L*)`` for
    the scaled minimum size (``None``: every block at ``min_size``); the record lists the excluded slices, the blocks,
    their id offsets, budgets and the constant blocks (which carry no id)."""
    image = np.asarray(image)
    excluded = sorted({int(z) for z in excluded})
    blocks = blocks_of(image.shape[0], excluded)
    budgets = [min_size if rule is None else block_budget(stop - start, min_size, rule[1], rule[0])
               for start, stop in blocks]
    volume = np.zeros(image.shape, dtype=np.int32)
    offsets, constant, running = [], [], 0
    for index, ((start, stop), budget) in enumerate(zip(blocks, budgets, strict=True)):
        offsets.append(running)
        block = image[start:stop]
        if float(np.ptp(block)) == 0.0:
            constant.append(index)
            continue
        local = supervoxels_of(block, spacing_zxy, min_size=budget, body_threshold=body_threshold)
        volume[start:stop] = np.where(local > 0, local + np.int32(running), 0).astype(np.int32)
        running += int(local.max())
    record = dict(excluded=excluded, blocks=[[a, b] for a, b in blocks], offsets=offsets, budgets=budgets,
                  constant_blocks=constant)
    return volume, record


# ---------------------------------------------------------------------------------------------------------------------
# Reading the prepared volumes

def read_nifti(path: str | os.PathLike) -> tuple[np.ndarray, tuple[float, float, float]]:
    """A single-file NIfTI-1 volume (``.nii`` or ``.nii.gz``) as ``[Z, Y, X]`` in its stored type and its spacing
    ``(z, x, y)`` as ITK reports the header's ``pixdim`` (six significant digits, ``%g``). Intensity scaling is
    refused."""
    raw = gzip.open(path, "rb").read() if str(path).endswith(".gz") else Path(path).read_bytes()
    if len(raw) < 352:
        raise ValueError(f"{path}: not a single-file NIfTI-1 volume")
    endian = "<" if struct.unpack("<i", raw[:4])[0] == 348 else ">"
    if struct.unpack(endian + "i", raw[:4])[0] != 348 or raw[344:347] != b"n+1":
        raise ValueError(f"{path}: not a single-file NIfTI-1 volume")
    dim = struct.unpack(endian + "8h", raw[40:56])
    datatype = struct.unpack(endian + "h", raw[70:72])[0]
    pixdim = struct.unpack(endian + "8f", raw[76:108])
    offset = int(struct.unpack(endian + "f", raw[108:112])[0])
    slope, intercept = struct.unpack(endian + "2f", raw[112:120])
    if datatype not in _NIFTI_TYPES or dim[0] != 3:
        raise ValueError(f"{path}: datatype {datatype} with {dim[0]} dimensions is not supported")
    if slope not in (0.0, 1.0) or intercept != 0.0:
        raise ValueError(f"{path}: intensity scaling ({slope}, {intercept}) is not supported")
    spacing = [float(f"{pixdim[k]:g}") for k in (1, 2, 3)]
    shape = tuple(int(v) for v in dim[1:4])
    data = np.frombuffer(raw, endian + _NIFTI_TYPES[datatype], count=int(np.prod(shape)), offset=offset)
    image = data.reshape(shape[::-1]).astype(data.dtype.newbyteorder("="), copy=True)
    return image, (spacing[2], spacing[0], spacing[1])


# ---------------------------------------------------------------------------------------------------------------------
# Hashes and artefacts

def array_sha256(volume: np.ndarray) -> str:
    """SHA-256 of an array's dtype and shape (sorted JSON), then its bytes."""
    volume = np.ascontiguousarray(volume)
    meta = json.dumps(dict(dtype=str(volume.dtype), shape=list(volume.shape)), sort_keys=True).encode()
    return hashlib.sha256(meta + volume.tobytes()).hexdigest()


def data_sha256(hashes: Mapping[str, str]) -> str:
    """The data hash of a set of supervoxel volumes (scan id -> :func:`array_sha256`), over ADNet's file names."""
    named = {f"{NAME_PREFIX}{scan}.nii.gz": value for scan, value in hashes.items()}
    return hashlib.sha256(json.dumps(named, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _member(name: str) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name, date_time=_ZIP_DATE)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.create_system = 3
    info.external_attr = 0o644 << 16
    return info


def save_supervoxels(path: str | os.PathLike, volumes: Mapping[str, np.ndarray],
                     metadata: Mapping | None = None) -> dict:
    """Write an artefact (module docstring); returns its manifest (with ``data_sha256``)."""
    scans = {}
    for scan in sorted(volumes, key=int):
        volume = np.ascontiguousarray(volumes[scan], dtype=np.int32)
        values = np.unique(volume)
        scans[str(scan)] = dict(array_sha256=array_sha256(volume), shape=list(volume.shape), dtype=str(volume.dtype),
                                supervoxels=int(np.count_nonzero(values)), max_id=int(values.max()))
    manifest = dict(dict(metadata or {}), schema=SCHEMA, scans=scans,
                    data_sha256=data_sha256({scan: entry["array_sha256"] for scan, entry in scans.items()}))
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    with zipfile.ZipFile(part, "w") as archive:
        archive.writestr(_member(MANIFEST), json.dumps(manifest, indent=1, sort_keys=True).encode() + b"\n",
                         compresslevel=6)
        for scan in scans:
            buffer = io.BytesIO()
            np.lib.format.write_array(buffer, np.ascontiguousarray(volumes[scan], dtype=np.int32), version=(1, 0),
                                      allow_pickle=False)
            archive.writestr(_member(f"{scan}.npy"), buffer.getvalue(), compresslevel=6)
    os.replace(part, target)
    return manifest


def read_manifest(path: str | os.PathLike) -> dict:
    with zipfile.ZipFile(path) as archive:
        if archive.namelist()[:1] != [MANIFEST]:
            raise ValueError(f"{Path(path).name}: not a supervoxel artefact ({MANIFEST} first)")
        manifest = json.loads(archive.read(MANIFEST))
    if not isinstance(manifest.get("scans"), dict):
        raise ValueError(f"{Path(path).name}: the manifest lists no scans")
    return manifest


def load_supervoxels(path: str | os.PathLike, *, sha256: str | None = None,
                     scans: Iterable[str] | None = None) -> tuple[dict[str, np.ndarray], dict]:
    """``(scan id -> int32 [Z, Y, X], manifest)`` of an artefact; the file's SHA-256 is checked when given, and every
    array read is checked against the manifest's hash. ``scans`` (default: all) must all be present."""
    path = Path(path)
    if sha256 is not None:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != str(sha256).lower():
            raise ValueError(f"{path.name}: SHA-256 {digest} differs from the expected {str(sha256).lower()}")
    manifest = read_manifest(path)
    wanted = list(manifest["scans"]) if scans is None else [str(s) for s in scans]
    missing = [scan for scan in wanted if scan not in manifest["scans"]]
    if missing:
        raise ValueError(f"{path.name}: no supervoxels for scans {missing}")
    volumes = {}
    with zipfile.ZipFile(path) as archive:
        for scan in wanted:
            with archive.open(f"{scan}.npy") as handle:
                volume = np.lib.format.read_array(io.BytesIO(handle.read()), allow_pickle=False)
            if array_sha256(volume) != manifest["scans"][scan]["array_sha256"]:
                raise ValueError(f"{path.name}: the supervoxels of scan {scan} differ from the manifest's hash")
            volumes[scan] = volume
    return volumes, manifest


def generate_supervoxels(images: Mapping[str, Callable[[], tuple[np.ndarray, Sequence[float]]]], *,
                         excluded: Mapping[str, Iterable[int]] | None = None,
                         rule: tuple[int, int | None] | None = None, min_size: int = MIN_SIZE,
                         log: Callable[[str], None] | None = None) -> tuple[dict[str, np.ndarray], dict]:
    """Every scan's supervoxels. ``images`` maps a scan id to a loader of ``(image, spacing (z, x, y))``; with
    ``excluded`` (scan id -> excluded slices) the strict form (:func:`clean_supervoxels`, scaled by ``rule``).
    Returns the volumes and a record per scan."""
    volumes, records = {}, {}
    for scan in sorted(images, key=int):
        image, spacing = images[scan]()
        if excluded is None:
            volumes[scan] = supervoxels_of(image, spacing, min_size=min_size)
            records[scan] = dict(spacing_zxy=[float(v) for v in spacing])
        else:
            volumes[scan], record = clean_supervoxels(image, spacing, excluded[scan], min_size=min_size, rule=rule)
            records[scan] = dict(record, spacing_zxy=[float(v) for v in spacing])
        if log is not None:
            log(f"supervoxels of scan {scan}: {int(np.count_nonzero(np.unique(volumes[scan])))}")
    return volumes, records


def prepared_supervoxels(folder: str | os.PathLike, *, scans: Iterable[str] | None = None,
                         excluded: Mapping[str, Iterable[int]] | None = None,
                         rule: tuple[int, int | None] | None = None, min_size: int = MIN_SIZE,
                         log: Callable[[str], None] | None = None) -> tuple[dict[str, np.ndarray], dict]:
    """:func:`generate_supervoxels` over the ``image_<id>.nii.gz`` volumes of a prepared dataset folder."""
    folder = Path(folder)
    ids = [p.name[len("image_"):-len(".nii.gz")] for p in folder.glob("image_*.nii.gz")]
    ids = sorted(ids if scans is None else [str(s) for s in scans], key=int)
    loaders = {scan: (lambda scan=scan: read_nifti(folder / f"image_{scan}.nii.gz")) for scan in ids}
    return generate_supervoxels(loaders, excluded=excluded, rule=rule, min_size=min_size, log=log)


def avx512_features() -> list[str]:
    """NumPy's AVX-512 dispatch targets active in this process (empty on the AVX2 path; module docstring)."""
    try:
        from numpy._core._multiarray_umath import __cpu_features__ as features
    except ImportError:
        from numpy.core._multiarray_umath import __cpu_features__ as features
    return sorted(name for name, on in features.items() if on and name.startswith("AVX512"))


def build_supervoxels(root: str | os.PathLike, dataset: str, *, group: str | None = None, min_size: int = MIN_SIZE,
                      log: Callable[[str], None] | None = None) -> tuple[dict[str, np.ndarray], dict]:
    """The supervoxels of every scan of a prepared dataset (``root``: the prepared root or the dataset's folder) and
    the metadata to save them with: the full-volume form, or with ``group`` the strict Setting 2 form of that test
    group (the excluded slices by SSL-ALPNet's rule from the class-slice index, the group's :data:`STRICT_RULES`)."""
    from .settings import admissible_slices
    from .volumes import PreparedDataset

    data = PreparedDataset(root, dataset)
    metadata = dict(dataset=data.spec.name, min_size=int(min_size), group=group, body_threshold=BODY_THRESHOLD)
    excluded = rule = None
    if group is not None:
        depth = {scan: int(data.label(scan).shape[0]) for scan in data.scan_ids()}
        admitted = admissible_slices(data.classmap(), data.spec, "strict", depth, group=group, scans=list(depth))
        excluded = {scan: sorted(set(range(depth[scan])) - set(admitted[scan])) for scan in depth}
        rule = STRICT_RULES[(data.spec.name, group)]
        metadata.update(rule=dict(l0=rule[0], l_star=rule[1]), excluded=excluded)
    volumes, records = prepared_supervoxels(data.folder, excluded=excluded, rule=rule, min_size=min_size, log=log)
    metadata["records"] = records
    return volumes, metadata
