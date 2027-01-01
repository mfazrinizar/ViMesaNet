# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""List, download and verify the released weights (downloads need ``pip install vimesanet[hub]``).

    vimesanet-weights list                                        every released file
    vimesanet-weights download --imagenet                         the ImageNet-1k ViMesaNet-T, -S and -B weights
    vimesanet-weights download --run chaost2_s1                   the 15 models of a few-shot configuration
    vimesanet-weights download vimesanet_s_in1k_e300.safetensors  one file, by name or release path
    vimesanet-weights verify                                      check the files under weights/ against the manifest

Files are written to ``<out>/<release path>`` (default ``weights/``, the layout ``vimesanet-train`` and
``vimesanet-evaluate`` read) and kept only when their SHA-256 equals the manifest's (``weights/MANIFEST.json`` of the
repository, or ``--manifest``).
"""
from __future__ import annotations

import argparse

from .. import hub


def _entries(a) -> list[dict]:
    return hub.read_manifest(a.manifest, repo=a.repo, revision=a.revision)


def _selected(a, entries: list[dict]) -> list[dict]:
    try:
        chosen = [hub.find(entries, name) for name in a.names]
    except KeyError as error:
        raise SystemExit(error.args[0]) from None
    if a.imagenet:
        chosen += hub.select(entries, imagenet=True)
    for run in a.run or ():
        found = hub.select(entries, run=run)
        if not found:
            raise SystemExit(f"the manifest lists no files of {run}")
        chosen += found
    if a.all:
        chosen += entries
    return list({e["file"]: e for e in chosen}.values())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("list", "download", "verify"))
    ap.add_argument("names", nargs="*", help="file names or release paths")
    ap.add_argument("--run", action="append", help="every model of a few-shot configuration (repeatable)")
    ap.add_argument("--imagenet", action="store_true", help="the ImageNet-1k backbones")
    ap.add_argument("--all", action="store_true", help="every released file")
    ap.add_argument("--out", default="weights", help="download folder (default: weights)")
    ap.add_argument("--manifest", help="the manifest (default: the repository's weights/MANIFEST.json)")
    ap.add_argument("--repo", default=hub.HF_REPO, help=f"the Hugging Face model repository (default {hub.HF_REPO})")
    ap.add_argument("--revision", help="a revision of the model repository")
    a = ap.parse_args(argv)
    entries = _entries(a)
    if a.command == "list":
        chosen = _selected(a, entries) if (a.names or a.imagenet or a.run or a.all) else entries
        for e in chosen:
            print(f"{e['file']}  {e['bytes']:>11,d} B  {e['trained_on']}", flush=True)
        print(f"{len(chosen)} files", flush=True)
        return 0
    chosen = _selected(a, entries) if a.command == "download" or a.names or a.imagenet or a.run else entries
    if a.command == "download":
        if not chosen:
            raise SystemExit("nothing to download: name files, --run, --imagenet or --all")
        for e in chosen:
            path = hub.download(e, a.out, repo=a.repo, revision=a.revision)
            print(f"{path}  ok", flush=True)
        return 0
    states = {e["file"]: hub.verify(e, a.out) for e in chosen}
    for file, state in states.items():
        print(f"{file}  {state}", flush=True)
    return 1 if any(state == "differs" for state in states.values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
