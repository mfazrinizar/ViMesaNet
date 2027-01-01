#!/usr/bin/env python3
# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Write ``weights/MANIFEST.json`` from the staged release (the folder uploaded as the model repository).

    python tools/write_manifest.py --release RELEASE_DIR --trained-on trained_on.json [--out weights/MANIFEST.json]

``RELEASE_DIR`` holds the files in the release layout of :mod:`vimesanet.hub` (``imagenet/...``, ``fewshot/<run>/...``).
``trained_on.json`` maps release paths or glob patterns (first match wins) to the hardware of each run, one of
``TPU v5e``, ``TPU v6e`` and ``NVIDIA T4``; every file must match one pattern::

    {"imagenet/*": "TPU v6e", "fewshot/chaost2_lenient/*": "NVIDIA T4", "fewshot/*": "TPU v5e"}

For every file the tool checks the name against the release layout, loads the weights (the tensors must match the
recorded state SHA-256), checks the few-shot seed and the steps against the file's metadata and the configuration
``configs/fewshot/<run>.yaml``, and records the file's size and SHA-256 with :data:`vimesanet.hub.MANIFEST_FIELDS`.
The manifest is written sorted by release path, then read back and validated; ``MANIFEST.json`` is also written into
``RELEASE_DIR`` so the model repository carries the same list.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from vimesanet import hub  # noqa: E402
from vimesanet.weights import FORMAT, read_metadata, state_sha256  # noqa: E402


def trained_on(path: str, patterns: dict[str, str]) -> str:
    for pattern, value in patterns.items():
        if fnmatch.fnmatchcase(path, pattern):
            if value not in hub.TRAINED_ON:
                raise SystemExit(f"{pattern}: {value!r} is not one of {hub.TRAINED_ON}")
            return value
    raise SystemExit(f"{path} matches no pattern of the trained-on mapping")


def config_steps(run: str) -> int | None:
    path = REPO / "configs" / "fewshot" / f"{run}.yaml"
    if not path.is_file():
        raise SystemExit(f"{run}: no configuration {path}")
    import yaml

    return int(yaml.safe_load(path.read_text())["train"]["steps"])


def entry(release: Path, path: Path, patterns: dict[str, str]) -> dict:
    name = path.relative_to(release).as_posix()
    named = hub.parse_file(name)
    from safetensors.torch import load_file

    metadata = read_metadata(path)
    if metadata.get("format") != FORMAT or "config" not in metadata:
        raise SystemExit(f"{name}: not a {FORMAT} weights file")
    digest = state_sha256(load_file(str(path)))
    if metadata.get("state_sha256") not in (None, digest):
        raise SystemExit(f"{name}: the tensors do not match the recorded state SHA-256")
    config = json.loads(metadata["config"])
    steps = None
    if named["cell"] != "imagenet":
        if metadata.get("model") != "ViMesaNetIC":
            raise SystemExit(f"{name}: not ViMesaNet-IC weights")
        if int(metadata.get("seed", named["seed"])) != named["seed"]:
            raise SystemExit(f"{name}: the file records seed {metadata['seed']}")
        steps, expected = int(metadata["steps"]), config_steps(named["run"])
        if steps != expected:
            raise SystemExit(f"{name}: {steps} steps, the configuration {named['run']} has {expected}")
    elif metadata.get("model") != "ViMesaNet":
        raise SystemExit(f"{name}: not ViMesaNet backbone weights")
    out = dict(file=name, bytes=path.stat().st_size, sha256=hub.file_sha256(path), state_sha256=digest,
               model=metadata["model"], config=config, weights=metadata.get("weights"), cell=named["cell"],
               group=named["group"], seed=named["seed"], fold=named["fold"], steps=steps,
               trained_on=trained_on(name, patterns))
    hub.check_entry(out)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--release", required=True, help="the staged release folder")
    ap.add_argument("--trained-on", required=True, help="JSON: release path or glob pattern -> hardware")
    ap.add_argument("--out", default=str(REPO / "weights" / hub.MANIFEST))
    a = ap.parse_args(argv)
    release = Path(a.release)
    patterns = json.loads(Path(a.trained_on).read_text())
    files = sorted(p for p in release.rglob("*.safetensors") if ".cache" not in p.parts)
    if not files:
        raise SystemExit(f"{release}: no safetensors files")
    entries = [entry(release, p, patterns) for p in files]
    text = json.dumps(entries, indent=1, sort_keys=True) + "\n"
    for target in (Path(a.out), release / hub.MANIFEST):
        target.write_text(text)
        hub.read_manifest(target)
        print(f"{target}: {len(entries)} files", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
