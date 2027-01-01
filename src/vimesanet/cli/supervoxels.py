# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Generate the supervoxel pseudo-labels of a prepared dataset, or convert released ones, into the artefact the
training configurations read (``data/supervoxels/supervoxels_<dataset>[_strict_<group>].npz`` by default).

    vimesanet-supervoxels CHAOST2 --data-root data                    every scan, full volumes (Setting 1, lenient)
    vimesanet-supervoxels CHAOST2 --data-root data --group lower      strict Setting 2, the kidneys' training slices
    vimesanet-supervoxels CMR --from-folder supervoxels_1000          ADNet-format volumes (super*_<id>.nii.gz)

The generation is NumPy's (:mod:`vimesanet.data.supervoxels`); its edge order follows NumPy's AVX2 sort kernel, so on
a CPU with AVX-512 run it with those targets disabled, as the error message shows (``--allow-avx512`` skips this
check). The artefact's data hash is printed; for the full-volume CHAOST2 and SABS supervoxels at the default minimum
size it is compared with that of ADNet's released supervoxels (exit status 1 if it differs).
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

from ..data import supervoxels as S
from ..data.datasets import DATASETS, dataset
from ..data.volumes import read_volume

_SUPERVOXEL_FILE = re.compile(r"^super[^/]*_(\d+)\.nii(\.gz)?$")


def default_out(name: str, group: str | None) -> Path:
    suffix = "" if group is None else f"_strict_{group}"
    return Path("data/supervoxels") / f"supervoxels_{name.lower()}{suffix}.npz"


def from_folder(folder: str | Path, spec) -> tuple[dict[str, np.ndarray], dict]:
    """Supervoxel volumes ``super*_<id>.nii[.gz]`` (one per scan, as the ADNet line distributes them) as int32."""
    files = {}
    for path in sorted(Path(folder).iterdir()):
        found = _SUPERVOXEL_FILE.match(path.name)
        if found:
            if found.group(1) in files:
                raise SystemExit(f"{folder}: scan {found.group(1)} has two supervoxel files")
            files[found.group(1)] = path
    if len(files) != spec.scans:
        raise SystemExit(f"{folder}: {len(files)} supervoxel volumes, {spec.name} has {spec.scans} scans")
    volumes = {}
    for scan in sorted(files, key=int):
        volume = read_volume(files[scan])
        if not np.array_equal(volume, np.rint(volume)) or volume.min() < 0 or volume.max() > np.iinfo(np.int32).max:
            raise SystemExit(f"{files[scan]}: supervoxel ids must be non-negative integers")
        volumes[scan] = np.ascontiguousarray(volume.astype(np.int32))
    return volumes, dict(dataset=spec.name, source="converted", files={s: p.name for s, p in files.items()})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=sorted(DATASETS))
    ap.add_argument("--data-root", default="data", help="the prepared root (default: data)")
    ap.add_argument("--group", choices=("lower", "upper"), help="strict Setting 2: the test group")
    ap.add_argument("--min-size", type=int, default=S.MIN_SIZE, help=f"minimum supervoxel size (default {S.MIN_SIZE})")
    ap.add_argument("--from-folder", help="convert the supervoxel volumes of this folder instead of generating them")
    ap.add_argument("--out", help="the artefact (default: data/supervoxels/supervoxels_<dataset>[_strict_<group>].npz)")
    ap.add_argument("--allow-avx512", action="store_true", help="generate on NumPy's AVX-512 path")
    a = ap.parse_args(argv)
    spec = dataset(a.dataset)
    out = Path(a.out) if a.out else default_out(spec.name, a.group)
    if a.from_folder:
        if a.group is not None:
            raise SystemExit("--group generates the strict form; it does not apply to --from-folder")
        volumes, metadata = from_folder(a.from_folder, spec)
    else:
        features = S.avx512_features()
        if features and not a.allow_avx512:
            command = " ".join(["vimesanet-supervoxels", *(sys.argv[1:] if argv is None else argv)])
            raise SystemExit("NumPy runs its AVX-512 kernels here; run\n"
                             f"  NPY_DISABLE_CPU_FEATURES=\"{' '.join(features)}\" {command}\n"
                             "or pass --allow-avx512 (module docstring)")
        volumes, metadata = S.build_supervoxels(a.data_root, spec.name, group=a.group, min_size=a.min_size,
                                                log=lambda line: print(line, flush=True))
    manifest = S.save_supervoxels(out, volumes, metadata)
    print(f"{out}: {len(volumes)} scans, data hash {manifest['data_sha256']}", flush=True)
    reference = S.ADNET_DATA_SHA256.get(spec.name)
    if reference and not a.from_folder and a.group is None and a.min_size == S.MIN_SIZE:
        if manifest["data_sha256"] != reference:
            print(f"the data hash differs from ADNet's released supervoxels ({reference})", flush=True)
            return 1
        print("equal to ADNet's released supervoxels", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
