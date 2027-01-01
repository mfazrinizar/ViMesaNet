# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Prepare a dataset from its raw release (needs ``pip install vimesanet[data]``).

    vimesanet-prepare chaost2 CHAOS_Train_Sets.zip --out data     CHAOS v1.03 (Zenodo record 3431873)
    vimesanet-prepare sabs RawData.zip --out data                 Synapse multi-organ CT (BTCV), 30 labelled scans
    vimesanet-prepare cmr CMR_SOURCE --out data                   MS-CMRSeg bSSFP, preprocessed volumes (folder or
                                                                  archive of image_<id>.nii.gz / label_<id>.nii.gz)

CHAOS must be release v1.03 (``CHAOS_Train_Sets.zip`` of Zenodo record 3431873): the earlier release differs in the
labels of patient 38. The archive's MD5 is checked against v1.03's; ``--skip-md5`` accepts another archive holding the
same members (for instance a re-packed copy), which must hold the v1.03 labels. The volumes are written to
``<out>/<dataset folder>`` with ``classmap_1.json`` and a ``manifest.json`` of every file's SHA-256.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from ..data import prepare as P

CHAOS_V103_MD5 = "df21053002a1cc86df918a87da3b2c19"
CHAOS_FIRST_RELEASE_MD5 = "3f6c9f1dbb95e91cb807b44bf4aceba9"


def md5_file(path: str | Path) -> str:
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_md5(path: str | Path, expected: str | None, *, dataset: str) -> None:
    if expected is None:
        return
    found = md5_file(path)
    if found == expected.lower():
        return
    if dataset == "chaost2" and found == CHAOS_FIRST_RELEASE_MD5:
        raise SystemExit(f"{path} is the first CHAOS release (Zenodo record 3362845); use v1.03 (record 3431873)")
    raise SystemExit(f"{path}: MD5 {found} differs from the expected {expected}"
                     + (" (CHAOS v1.03); --skip-md5 accepts another archive" if dataset == "chaost2" else ""))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=("chaost2", "sabs", "cmr"))
    ap.add_argument("source", help="the raw archive (CHAOS, BTCV) or the preprocessed volumes (CMR: folder or archive)")
    ap.add_argument("--out", default="data", help="the prepared root (default: data)")
    ap.add_argument("--scans", nargs="+", help="chaost2: prepare these patient ids only")
    ap.add_argument("--md5", help="sabs, cmr: the archive's expected MD5")
    ap.add_argument("--skip-md5", action="store_true", help="chaost2: accept an archive other than v1.03's zip")
    ap.add_argument("--work", help="cmr: folder for the temporary extraction (default: the system's)")
    a = ap.parse_args(argv)
    source = Path(a.source)
    if not source.exists():
        raise SystemExit(f"{source} does not exist")
    if a.dataset == "chaost2":
        check_md5(source, None if a.skip_md5 else CHAOS_V103_MD5, dataset="chaost2")
        manifest = P.prepare_chaos(source, a.out, scans=a.scans)
    elif a.dataset == "sabs":
        check_md5(source, a.md5, dataset="sabs")
        manifest = P.prepare_sabs(source, a.out)
    else:
        if a.md5 is not None and source.is_file():
            check_md5(source, a.md5, dataset="cmr")
        manifest = P.prepare_cmr(source, a.out, work=a.work)
    print(f"{manifest['dataset']}: {len(manifest['scans'])} scans prepared under {Path(a.out).resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
