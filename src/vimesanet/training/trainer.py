# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Training ViMesaNet-IC on the self-supervised episodes of one fold (:func:`train`).

The run:

1. data: the fold's training scans as the model reads them (MR: per-volume z-score; CT: the training scans'
   statistics), their supervoxels, and in Setting 2 the excluded slices (:func:`vimesanet.data.admissible_slices`);
2. the episode stream (:class:`vimesanet.data.episodes.EpisodeStream`): step ``s`` trains on episodes
   ``s B .. s B + B - 1``;
3. the model: ``torch.manual_seed(seed)``, then the build (trunk, decoder, reads) and the ImageNet trunk weights; the
   moving average starts from these weights;
4. every step (the model in training mode): the transductive passes and their combined loss
   (:mod:`vimesanet.training.losses`), the backward pass (with ``microbatch``, the passes and gradients of each
   microbatch in turn, each loss weighted by its share of the batch, the gradients summed), the global gradient-norm
   clip, AdamW at the step's learning rates, then the moving average. A non-finite loss or gradient norm stops the run
   before the update;
5. a checkpoint every ``commit_every`` steps (:mod:`vimesanet.training.checkpoint`); a run started again continues
   from it, bit for bit on the same machine and thread count;
6. the final weights, without any selection: ``final_ema.safetensors`` (the moving average, the released weights),
   ``final.safetensors`` (the raw weights) and ``run.json`` (the configuration, the log and the state hashes).

The only random draws on the torch generator are stochastic depth's; the episodes draw from their own generators.
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..data.datasets import ORGANS, DatasetSpec
from ..data.episodes import KINDS, EpisodeStream, collate
from ..data.folds import Fold, training_folds
from ..data.settings import admissible_slices, scored_classes
from ..data.supervoxels import array_sha256, load_supervoxels
from ..data.volumes import PreparedDataset
from ..models.registry import build_model
from ..weights import load_imagenet_backbone, save_state, state_sha256
from .checkpoint import load_checkpoint, save_checkpoint
from .config import TrainConfig
from .ema import EMA
from .losses import combine_passes, segmentation_loss
from .optim import build_optimizer, set_learning_rates

CHECKPOINT = "checkpoint.safetensors"
FINAL, FINAL_EMA, RECORD = "final.safetensors", "final_ema.safetensors", "run.json"
TENSOR_KEYS = ("support_img", "support_mask", "query_img", "query_mask")


@dataclass
class TrainingData:
    """A fold's training data as the run reads it."""

    spec: DatasetSpec
    fold: Fold
    images: dict[str, np.ndarray]
    supervoxels: dict[str, np.ndarray]
    excluded: dict[str, list[int]] | None
    ct_stats: tuple[float, float] | None
    record: dict


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def load_training_data(config: TrainConfig) -> TrainingData:
    """The fold's training scans, their supervoxels and the excluded slices (module docstring, 1)."""
    data = PreparedDataset(config.data_root, config.dataset)
    spec = data.spec
    if config.setting == "lenient" and tuple(spec.class_name(c) for c in spec.classes) != ORGANS:
        raise ValueError(f"the lenient setting is defined on the four abdominal organs, not on {spec.name}")
    fold = training_folds(data.scan_ids(), spec)[config.fold]
    ct_stats = data.ct_statistics(fold.train) if spec.modality == "CT" else None
    images = data.volumes(fold.train, ct_stats=ct_stats, size=config.size).images
    volumes, manifest = load_supervoxels(config.supervoxels, sha256=config.supervoxels_sha256, scans=fold.train)
    excluded = None
    if config.setting != "s1":
        depth = {scan: images[scan].shape[0] for scan in fold.train}
        admitted = admissible_slices(data.classmap(), spec, config.setting, depth, group=config.group,
                                     scans=fold.train)
        excluded = {scan: sorted(set(range(depth[scan])) - set(admitted[scan])) for scan in fold.train}
    if config.setting == "strict":
        held = [scan for scan in fold.train if excluded[scan] and np.asarray(volumes[scan])[excluded[scan]].any()]
        if held:
            raise ValueError(f"the supervoxels label excluded slices of scans {held}: strict Setting 2 trains on the "
                             "supervoxels of the admissible slices only (vimesanet.data.supervoxels.clean_supervoxels)")
    record = dict(
        dataset=spec.name, fold=fold.index, train=list(fold.train), ct_stats=ct_stats,
        images_sha256=hashlib.sha256("".join(array_sha256(images[s]) for s in fold.train).encode()).hexdigest(),
        supervoxels_sha256=hashlib.sha256(
            "".join(manifest["scans"][s]["array_sha256"] for s in fold.train).encode()).hexdigest(),
        excluded=None if excluded is None else sum(len(v) for v in excluded.values()))
    return TrainingData(spec=spec, fold=fold, images=images, supervoxels=volumes, excluded=excluded,
                        ct_stats=ct_stats, record=record)


def build_stream(config: TrainConfig, data: TrainingData) -> EpisodeStream:
    """The run's episode stream (module docstring, 2)."""
    return EpisodeStream(data.images, data.supervoxels, seed=config.seed, n_episodes=config.n_episodes,
                         modality=data.spec.modality, settings=config.episode_settings(), excluded=data.excluded)


def build_training_model(config: TrainConfig) -> nn.Module:
    """The seeded build and the ImageNet trunk weights (module docstring, 3)."""
    torch.manual_seed(config.seed)
    model = build_model(config.model, **config.model_overrides)
    if config.init is not None:
        load_imagenet_backbone(model.backbone, config.init, sha256=config.init_sha256)
    return model


def training_step(model: nn.Module, optimizer: torch.optim.Optimizer, batch: dict, *, clip: float = 1.0,
                  microbatch: int | None = None, first_pass_weight: float = 1.0) -> dict:
    """One optimiser step on a batch (module docstring, 4); returns the loss, the passes' losses and the pre-clip
    gradient norm as tensors. The learning rates are the optimiser's as set."""
    support, mask, query, target = (batch[k] for k in TENSOR_KEYS)
    size = int(support.shape[0])
    if microbatch is None or microbatch >= size:
        passes = model.forward_passes(support, mask, query)
        losses = [segmentation_loss(logits, target) for logits in passes]
        loss = combine_passes(losses, first_pass_weight)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        values = [part.detach() for part in losses]
    else:
        params = [p for p in model.parameters() if p.requires_grad]
        grads: list = [None] * len(params)
        values = None
        for at in range(0, size, microbatch):
            part = slice(at, at + microbatch)
            share = int(support[part].shape[0]) / size
            passes = model.forward_passes(support[part], mask[part], query[part])
            losses = [segmentation_loss(logits, target[part]) for logits in passes]
            found = torch.autograd.grad(share * combine_passes(losses, first_pass_weight), params, allow_unused=True)
            for index, gradient in enumerate(found):
                if gradient is not None:
                    grads[index] = gradient if grads[index] is None else grads[index] + gradient
            held = [share * value.detach() for value in losses]
            values = held if values is None else [a + b for a, b in zip(values, held, strict=True)]
            del passes, losses, found
        optimizer.zero_grad(set_to_none=True)
        for p, gradient in zip(params, grads, strict=True):
            p.grad = gradient
        loss = combine_passes(values, first_pass_weight)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=False)
    if not (torch.isfinite(loss.detach()) and torch.isfinite(norm)):
        raise FloatingPointError(f"non-finite training step: loss {float(loss.detach())}, gradient norm {float(norm)}")
    optimizer.step()
    return dict(loss=loss.detach(), passes=torch.stack(values), norm=norm.detach())


def batches(stream: EpisodeStream, start: int, steps: int, batch: int, workers: int = 0) -> Iterator[dict]:
    """The batches of steps ``start .. steps - 1`` (episodes in order; the global generator is not touched)."""
    loader = torch.utils.data.DataLoader(stream, batch_size=batch, sampler=range(start * batch, steps * batch),
                                         num_workers=workers, collate_fn=collate, generator=torch.Generator())
    return iter(loader)


def _versions(device: torch.device) -> dict:
    return dict(python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
                device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                threads=torch.get_num_threads())


def _rng_sha256(device: torch.device) -> str:
    digest = hashlib.sha256(torch.get_rng_state().numpy().tobytes())
    if device.type == "cuda":
        digest.update(torch.cuda.get_rng_state(device).numpy().tobytes())
    return digest.hexdigest()


def _evaluate(model: nn.Module, config: TrainConfig, protocols) -> dict:
    """Optional: the protocols scored with the trained weights (no adaptation)."""
    from ..evaluation import run_value, score_fold, scoring_inputs

    data = PreparedDataset(config.data_root, config.dataset)
    classes = scored_classes(data.spec, config.setting, config.group)
    out = {}
    for protocol in protocols:
        fold, volumes = scoring_inputs(data, protocol, config.fold, size=config.size)
        scores = score_fold(model, volumes, fold, data.spec, classes, protocol=protocol, forms=("zero",),
                            classmap=data.classmap() if protocol == "EP1" else None)
        out[protocol] = run_value(scores.rows, "zero")
    return out


def train(config: TrainConfig | dict, *, log: Callable[[str], None] | None = print) -> dict:
    """Run (or continue) one training run (module docstring); returns its record (``run.json``), with ``status``
    ``completed`` or ``paused`` (at ``stop_after``)."""
    config = config if isinstance(config, TrainConfig) else TrainConfig.from_dict(config)
    say = log or (lambda message: None)
    out = Path(config.out)
    if config.resume and (out / RECORD).is_file():
        record = json.loads((out / RECORD).read_text())
        if record.get("status") == "completed":
            say(f"{out}: already completed")
            return record
    out.mkdir(parents=True, exist_ok=True)
    device = resolve_device(config.device)
    started = time.monotonic()
    data = load_training_data(config)
    stream = build_stream(config, data)
    key = config.key(data.record)
    model = build_training_model(config).to(device)
    optimizer = build_optimizer(model, lr=config.lr, shell_lr_multiplier=config.shell_lr_multiplier,
                                weight_decay=config.weight_decay, betas=config.betas, eps=config.eps)
    ema = EMA(model, config.ema_decay)
    initial_sha256 = state_sha256(model.state_dict())
    state = dict(step=0, key=key, initial_state_sha256=initial_sha256, log=[], sessions=[])
    checkpoint = out / CHECKPOINT
    if config.resume and checkpoint.is_file():
        state = load_checkpoint(checkpoint, model, optimizer, ema, device)
        if state["key"] != key:
            raise ValueError(f"{checkpoint} belongs to another run (its options or data differ)")
        say(f"resumed at step {state['step']}/{config.steps}")
    state["sessions"].append(dict(start=state["step"], versions=_versions(device)))
    stop = config.stop_after if config.stop_after is not None else config.steps
    window = dict(steps=0, loss=0.0, norm=0.0, clipped=0, passes=None, kinds=[0] * len(KINDS))
    model.train()
    step, tick = state["step"], time.monotonic()
    for batch in batches(stream, step, stop, config.batch, config.workers):
        if int(batch["index"][0]) != step * config.batch:
            raise RuntimeError("the episode stream is out of step")
        lr = set_learning_rates(optimizer, step, config.steps, config.warmup)
        tensors = {k: batch[k].to(device, non_blocking=True) for k in TENSOR_KEYS}
        result = training_step(model, optimizer, tensors, clip=config.clip, microbatch=config.microbatch,
                               first_pass_weight=config.first_pass_weight)
        ema.update(model)
        step += 1
        loss, norm = float(result["loss"]), float(result["norm"])
        passes = result["passes"].tolist()
        window["steps"] += 1
        window["loss"] += loss
        window["norm"] += norm
        window["clipped"] += int(norm > config.clip)
        window["passes"] = passes if window["passes"] is None else [a + b for a, b in zip(window["passes"], passes,
                                                                                         strict=True)]
        for kind in batch["kind"].tolist():
            window["kinds"][kind] += 1
        if step % config.log_every == 0 or step == stop:
            n = window["steps"]
            row = dict(step=step, loss=window["loss"] / n, pass_loss=[v / n for v in window["passes"]],
                       grad_norm=window["norm"] / n, clipped=window["clipped"] / n, lr=lr,
                       kinds=dict(zip(KINDS, window["kinds"], strict=True)), seconds=time.monotonic() - tick)
            state["log"].append(row)
            say(f"step {step}/{config.steps} loss {row['loss']:.4f} lr {lr:.2e} ({row['seconds']:.0f} s)")
            window = dict(steps=0, loss=0.0, norm=0.0, clipped=0, passes=None, kinds=[0] * len(KINDS))
        if step % config.commit_every == 0 or step == stop < config.steps:
            state["step"] = step
            save_checkpoint(checkpoint, model, optimizer, ema, state, device)
    state["step"] = step
    record = dict(config=config.to_dict(), data=data.record, key=key, steps_done=step, steps=config.steps,
                  initial_state_sha256=initial_sha256, log=state["log"], sessions=state["sessions"],
                  seconds=round(time.monotonic() - started, 1))
    if step < config.steps:
        record["status"] = "paused"
        (out / RECORD).write_text(json.dumps(record, indent=1, sort_keys=True, allow_nan=False) + "\n")
        say(f"paused at step {step}/{config.steps}")
        return record
    metadata = dict(dataset=config.dataset, setting=config.setting, group=str(config.group), fold=str(config.fold),
                    seed=str(config.seed), steps=str(config.steps))
    record.update(status="completed", final_rng_sha256=_rng_sha256(device), ema_updates=ema.updates,
                  final_state_sha256=state_sha256(model.state_dict()),
                  final_ema_state_sha256=state_sha256(ema.state_dict()))
    record["final_ema_sha256"] = save_state(ema.state_dict(), model.config, out / FINAL_EMA,
                                            model=type(model).__name__, metadata=dict(metadata, weights="ema"))
    if config.keep_raw:
        record["final_sha256"] = save_state(model.state_dict(), model.config, out / FINAL,
                                            model=type(model).__name__, metadata=dict(metadata, weights="raw"))
    if config.evaluation:
        evaluated = ema.copy_to(build_model(config.model, **config.model_overrides).to(device))
        record["evaluation"] = dict(ema=_evaluate(evaluated, config, config.evaluation),
                                    raw=_evaluate(model, config, config.evaluation))
    (out / RECORD).write_text(json.dumps(record, indent=1, sort_keys=True, allow_nan=False) + "\n")
    checkpoint.unlink(missing_ok=True)
    if not all(math.isfinite(row["loss"]) for row in record["log"]):
        raise FloatingPointError("a non-finite loss in the log")
    say(f"completed {config.steps} steps: {out / FINAL_EMA}")
    return record
