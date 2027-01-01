# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""The released weights on the Hugging Face Hub: file names, the manifest and checked downloads
(``pip install vimesanet[hub]``).

The model repository :data:`HF_REPO` holds safetensors files (:mod:`vimesanet.weights`) in this layout::

    imagenet/vimesanet_{t,s,b}_in1k_e300.safetensors                       the ImageNet-1k backbones
    fewshot/<run>/vimesanet_s_ic_<run>_seed<seed>_fold<fold>.safetensors    the few-shot models (moving-average weights)

``<run>`` is the name of a few-shot configuration (``configs/fewshot/<run>.yaml``): the cell, with the test group in
strict Setting 2 (``chaost2_strict_lower``). The manifest (``weights/MANIFEST.json`` in the repository, also
``MANIFEST.json`` in the model repository) lists every file with its SHA-256 (:data:`MANIFEST_FIELDS`); a download is
kept only when its SHA-256 equals the manifest's.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Iterable, Mapping
from pathlib import Path

HF_REPO = "mfazrinizar/ViMesaNet"
MANIFEST = "MANIFEST.json"
SIZES = ("t", "s", "b")
TRAINED_ON = ("TPU v5e", "TPU v6e", "NVIDIA T4")
MANIFEST_FIELDS = ("file", "bytes", "sha256", "state_sha256", "model", "config", "weights", "cell", "group", "seed",
                   "fold", "steps", "trained_on")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_FEWSHOT = re.compile(r"fewshot/([a-z0-9_]+)/vimesanet_s_ic_\1_seed(\d+)_fold(\d+)\.safetensors")
_IMAGENET = re.compile(r"imagenet/vimesanet_([tsb])_in1k_e300\.safetensors")
GROUP_SUFFIXES = ("_lower", "_upper")


def imagenet_file(size: str) -> str:
    """The release path of the ImageNet-1k ViMesaNet-T, -S or -B weights."""
    if size.lower() not in SIZES:
        raise ValueError(f"size must be one of {SIZES}")
    return f"imagenet/vimesanet_{size.lower()}_in1k_e300.safetensors"


def fewshot_file(run: str, seed: int, fold: int) -> str:
    """The release path of a few-shot model (module docstring)."""
    return f"fewshot/{run}/vimesanet_s_ic_{run}_seed{int(seed)}_fold{int(fold)}.safetensors"


def split_run(run: str) -> tuple[str, str | None]:
    """``(cell, group)`` of a run name: ``chaost2_strict_lower`` -> ``("chaost2_strict", "lower")``."""
    for suffix in GROUP_SUFFIXES:
        if run.endswith(suffix):
            return run[: -len(suffix)], suffix[1:]
    return run, None


def parse_file(path: str) -> dict:
    """The cell, group, seed and fold a release path names (``None`` for the backbones' seed and fold)."""
    found = _FEWSHOT.fullmatch(path)
    if found:
        cell, group = split_run(found.group(1))
        return dict(run=found.group(1), cell=cell, group=group, seed=int(found.group(2)), fold=int(found.group(3)))
    found = _IMAGENET.fullmatch(path)
    if found:
        return dict(run=f"vimesanet_{found.group(1)}", cell="imagenet", group=None, seed=None, fold=None)
    raise ValueError(f"{path} is not a release file name (module docstring)")


def file_sha256(path: str | os.PathLike) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_entry(entry: Mapping) -> None:
    """Raise ``ValueError`` unless ``entry`` is a well-formed manifest entry."""
    missing = [k for k in MANIFEST_FIELDS if k not in entry]
    if missing:
        raise ValueError(f"manifest entry {entry.get('file')!r} misses {missing}")
    for key in ("sha256", "state_sha256"):
        if not isinstance(entry[key], str) or not _SHA256.fullmatch(entry[key]):
            raise ValueError(f"manifest entry {entry['file']!r}: {key} must be 64 lowercase hexadecimal digits")
    if entry["trained_on"] not in TRAINED_ON:
        raise ValueError(f"manifest entry {entry['file']!r}: trained_on must be one of {TRAINED_ON}")
    named = parse_file(entry["file"])
    if any(named[k] != entry[k] for k in ("cell", "group", "seed", "fold")):
        raise ValueError(f"manifest entry {entry['file']!r}: cell, group, seed or fold disagree with the file name")


def repository_manifest() -> Path | None:
    """``weights/MANIFEST.json`` of the source checkout this package runs from, if there is one."""
    path = Path(__file__).resolve().parents[2] / "weights" / MANIFEST
    return path if path.is_file() else None


def read_manifest(path: str | os.PathLike | None = None, *, repo: str = HF_REPO,
                  revision: str | None = None) -> list[dict]:
    """The manifest's entries: from ``path``, else the repository's ``weights/MANIFEST.json``, else the model
    repository's ``MANIFEST.json``."""
    if path is None:
        path = repository_manifest()
    if path is None:
        path = _hub_download(repo, MANIFEST, revision=revision, local_dir=None)
    entries = json.loads(Path(path).read_text())
    if not isinstance(entries, list):
        raise ValueError(f"{path}: the manifest is a JSON list of entries")
    for entry in entries:
        check_entry(entry)
    files = [e["file"] for e in entries]
    if len(set(files)) != len(files):
        raise ValueError(f"{path}: a file is listed twice")
    return entries


def find(entries: Iterable[Mapping], name: str) -> dict:
    """The entry of a release path or file name."""
    matches = [dict(e) for e in entries if name in (e["file"], Path(e["file"]).name)]
    if not matches:
        raise KeyError(f"{name} is not in the manifest")
    if len(matches) > 1:
        raise KeyError(f"{name} names several files; give the release path")
    return matches[0]


def select(entries: Iterable[Mapping], *, run: str | None = None, imagenet: bool = False) -> list[dict]:
    """The entries of a few-shot run name (``chaost2_s1``, ``chaost2_strict_lower``) or of the ImageNet backbones."""
    out = []
    for entry in entries:
        named = parse_file(entry["file"])
        if (imagenet and named["cell"] == "imagenet") or (run is not None and named["run"] == run):
            out.append(dict(entry))
    return out


def _hub_download(repo: str, filename: str, *, revision: str | None, local_dir: str | os.PathLike | None) -> str:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as error:
        raise ImportError("downloading the released weights needs huggingface_hub: pip install vimesanet[hub]") \
            from error
    kwargs = dict(repo_id=repo, filename=filename, revision=revision)
    if local_dir is not None:
        kwargs["local_dir"] = str(local_dir)
    return hf_hub_download(**kwargs)


def verify(entry: Mapping, root: str | os.PathLike = "weights") -> str:
    """``"ok"``, ``"missing"`` or ``"differs"``: the local copy of an entry under ``root`` against its SHA-256."""
    path = Path(root) / entry["file"]
    if not path.is_file():
        return "missing"
    return "ok" if file_sha256(path) == entry["sha256"] else "differs"


def download(entry: Mapping, root: str | os.PathLike = "weights", *, repo: str = HF_REPO,
             revision: str | None = None) -> Path:
    """Download one manifest entry to ``root/<release path>`` (kept when already there and intact); the file is
    removed and ``ValueError`` raised when its SHA-256 differs from the manifest's."""
    target = Path(root) / entry["file"]
    if verify(entry, root) == "ok":
        return target
    path = Path(_hub_download(repo, entry["file"], revision=revision, local_dir=root))
    digest = file_sha256(path)
    if digest != entry["sha256"]:
        path.unlink(missing_ok=True)
        raise ValueError(f"{entry['file']}: SHA-256 {digest} differs from the manifest's {entry['sha256']}")
    return path
