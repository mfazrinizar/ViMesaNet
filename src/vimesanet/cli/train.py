# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Train the runs of a few-shot configuration: one run per seed and fold, each writing ``<out>/<name>/seed<seed>/
fold<fold>/`` (``final_ema.safetensors``, the weights that are evaluated; ``final.safetensors``; ``run.json``). A run
started again continues from its last checkpoint.

    vimesanet-train --config configs/fewshot/chaost2_s1.yaml                      all 15 runs, one after another
    vimesanet-train --config configs/fewshot/chaost2_s1.yaml --seeds 2104 --folds 0 --device cuda
    vimesanet-train --config configs/fewshot/sabs_strict_lower.yaml --set steps=6000

The trunk starts from the ImageNet-1k ViMesaNet-S weights (``vimesanet-weights download --imagenet``). ``--set``
changes a training option of the configuration (YAML values). ``--microbatch`` runs a batch in parts of that size, the
same step up to the summation order, with the activation memory of the part.
"""
from __future__ import annotations

import argparse

import torch

from .config import load_config


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="a configuration of configs/fewshot")
    ap.add_argument("--data-root", default="data", help="the prepared root (default: data)")
    ap.add_argument("--supervoxels-dir", default="data/supervoxels", help="folder of the supervoxel artefacts")
    ap.add_argument("--weights", default="weights", help="folder of the ImageNet weights (release layout)")
    ap.add_argument("--out", default="runs", help="the runs' root (default: runs)")
    ap.add_argument("--seeds", type=int, nargs="+", help="default: the configuration's")
    ap.add_argument("--folds", type=int, nargs="+", help="default: the configuration's")
    ap.add_argument("--device", default="auto", help="auto, cpu or cuda[:k]")
    ap.add_argument("--workers", type=int, default=0, help="episode loader processes")
    ap.add_argument("--microbatch", type=int, help="episodes per forward pass (gradients accumulated over the batch)")
    ap.add_argument("--stop-after", type=int, help="pause each run after this many steps (resumable)")
    ap.add_argument("--threads", type=int, help="CPU threads")
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                    help="change a training option, e.g. --set steps=6000")
    a = ap.parse_args(argv)
    config = load_config(a.config, [f"train.{item}" for item in a.overrides])
    if a.threads:
        torch.set_num_threads(a.threads)
    session = dict(device=a.device, workers=a.workers)
    if a.microbatch is not None:
        session["microbatch"] = a.microbatch
    if a.stop_after is not None:
        session["stop_after"] = a.stop_after
    from ..training import train

    for seed in a.seeds or config.seeds:
        for fold in a.folds or config.folds:
            run = config.train_config(seed=seed, fold=fold, data_root=a.data_root, out=a.out,
                                      supervoxels_dir=a.supervoxels_dir, weights_dir=a.weights, overrides=session)
            print(f"{config.name} seed {seed} fold {fold}: {run.out}", flush=True)
            record = train(run, log=lambda line: print(line, flush=True))
            print(f"{config.name} seed {seed} fold {fold}: {record['status']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
