# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Score few-shot models with test-time support adaptation and the per-slice decision rule, then aggregate the cell.

    vimesanet-evaluate --config configs/fewshot/chaost2_s1.yaml --weights weights
    vimesanet-evaluate --config configs/fewshot/chaost2_strict_lower.yaml configs/fewshot/chaost2_strict_upper.yaml
    vimesanet-evaluate --config configs/fewshot/ct2mri.yaml --weights weights --seeds 2104 --folds 0
    vimesanet-evaluate --config configs/fewshot/cmr.yaml --weights runs              models trained with vimesanet-train

For every configuration, seed and fold: the run's moving-average weights (``--weights``: the released files or a
training root), the protocol's fold and scans, and every salt scored (:func:`vimesanet.evaluation.score_fold`). The
rows of each fold are written to ``<out>/<name>/seed<seed>_fold<fold>_salt<salt>_<form>.json`` and reused when
present for the same weights and options. The cell: per (seed, fold) the mean over the salts, then the mean over the
pairs; for strict Setting 2 give the configurations of both groups (the kidneys come from the lower group's runs, liver
and spleen from the upper group's). The table is printed and written with every unit to ``<out>/<cell>.json`` and
``<out>/<cell>.md``; it lists the configured decision rule and the plain ``logits > 0`` rule (``t0``). Use another
``--out`` for another form or rule, so that the cell files of the configured ones are kept.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics as st
from collections.abc import Callable, Sequence
from pathlib import Path

import torch

from ..data.volumes import PreparedDataset
from ..evaluation import cell_value, class_values, pooled_value, results_table, score_fold, scoring_inputs, strict_unit
from ..evaluation.scoring import Row
from ..hub import file_sha256
from .config import TOP_FIELDS, RunConfig, load_config

MODEL_LABEL = "ViMesaNet-S-IC"


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def rules_of(config: RunConfig) -> tuple[str, ...]:
    return tuple(dict.fromkeys((config.evaluate.rule, "t0")))


def score_key(config: RunConfig, weights_sha256: str, seed: int, fold: int, salt: int) -> str:
    """What fixes a fold's rows: the evaluation options, the dataset, size and classes, the weights and the salt."""
    text = json.dumps(dict(evaluate=config.evaluate.record(), dataset=config.dataset, size=config.size,
                           classes=list(config.classes()), rules=list(rules_of(config)), weights=weights_sha256,
                           seed=seed, fold=fold, salt=salt), sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def fold_rows(config: RunConfig, data: PreparedDataset, weights: str | Path, seed: int, fold: int, out: str | Path,
              *, salts: Sequence[int] | None = None, device: torch.device | None = None,
              log: Callable[[str], None] = print) -> dict[int, list[Row]]:
    """The rows of one run (seed, fold) for every salt: read from ``out`` when already scored, else scored."""
    path = config.weights_path(weights, seed, fold)
    digest = file_sha256(path)
    spec = config.evaluate
    model = None
    out_rows = {}
    for salt in salts if salts is not None else spec.salts:
        folder = Path(out) / "pf" if spec.phase_fusion else Path(out)
        target = folder / config.name / f"seed{seed}_fold{fold}_salt{salt}_{spec.form}.json"
        key = score_key(config, digest, seed, fold, salt)
        if target.is_file():
            held = json.loads(target.read_text())
            if held.get("key") == key:
                out_rows[salt] = [Row(**row) for row in held["scores"]["rows"]]
                continue
        if model is None:
            from ..weights import load_model

            model = load_model(path).to(device or torch.device("cpu"))
            fold_spec, volumes = scoring_inputs(data, spec.protocol, fold, cross_domain=spec.cross_domain,
                                                size=config.size)
            classmap = data.classmap() if spec.protocol == "EP1" else None
        log(f"{config.name} seed {seed} fold {fold} salt {salt}: {path}")
        scores = score_fold(model, volumes, fold_spec, data.spec, config.classes(), protocol=spec.protocol,
                            forms=(spec.adaptation_form(),), salt=salt, classmap=classmap, rules=rules_of(config),
                            recipe=spec.adaptation_recipe(), phase_fusion=spec.phase_fusion,
                            progress=lambda line: log(f"  {line}"))
        target.parent.mkdir(parents=True, exist_ok=True)
        record = dict(key=key, config=config.name, weights=path.name, weights_sha256=digest, seed=seed, fold=fold,
                      salt=salt, evaluate=spec.record(), scores=scores.record())
        target.write_text(json.dumps(record) + "\n")
        out_rows[salt] = scores.rows
    return out_rows


def unit_values(config: RunConfig, rows: Sequence[Row], rule: str) -> dict[str, float]:
    """Class name -> value of one (seed, fold, salt), in reporting order."""
    read = config.evaluate.form
    if config.evaluate.value == "pooled":
        values = pooled_value(rows, read, rule)["classes"]
    else:
        values = class_values(rows, read, rule)
    missing = [name for name in config.class_names() if name not in values]
    if missing:
        raise ValueError(f"{config.name}: no rows of {missing}")
    return {name: values[name] for name in config.class_names()}


def combine(configs: Sequence[RunConfig], units: dict[str, dict[tuple, dict]]) -> tuple[list[str], dict[tuple, dict]]:
    """The cell's class columns and units ``(seed, fold, salt) -> rule -> class -> value``: one configuration's own,
    or the two groups of a strict Setting 2 cell joined by :func:`~vimesanet.evaluation.strict_unit`."""
    if len(configs) == 1:
        return configs[0].class_names(), units[configs[0].name]
    groups = {c.group: c for c in configs}
    if len(configs) != 2 or set(groups) != {"lower", "upper"} or len({(c.cell, c.dataset) for c in configs}) != 1:
        raise SystemExit("several configurations must be the lower and upper groups of one strict Setting 2 cell")
    lower, upper = units[groups["lower"].name], units[groups["upper"].name]
    if set(lower) != set(upper) or groups["lower"].evaluate != groups["upper"].evaluate:
        raise ValueError("strict groups must have the same evaluation settings and seed, fold and draw keys")
    spec = groups["lower"].spec
    joined = {key: {rule: strict_unit(lower[key][rule], upper[key][rule]) for rule in lower[key]}
              for key in sorted(set(lower) & set(upper))}
    return [spec.class_name(c) for c in spec.classes], joined


def summarise(configs: Sequence[RunConfig], units: dict[tuple, dict], columns: Sequence[str]) -> dict:
    """The cell per rule: ``mean`` (per (seed, fold) over the salts, then over the pairs), per class the same, and the
    number of pairs."""
    rules = rules_of(configs[0])
    out = {}
    for rule in rules:
        means = {key: st.fmean(unit[rule][c] for c in columns) for key, unit in units.items()}
        cell = cell_value(means)
        out[rule] = dict(mean=cell["mean"], n_pairs=cell["n_pairs"],
                         classes={c: cell_value({k: unit[rule][c] for k, unit in units.items()})["mean"]
                                  for c in columns})
    return out


def evaluate(configs: Sequence[RunConfig], *, data_root: str | Path, weights: str | Path, out: str | Path,
             seeds: Sequence[int] | None = None, folds: Sequence[int] | None = None,
             salts: Sequence[int] | None = None, device: torch.device | None = None,
             log: Callable[[str], None] = print) -> dict:
    """Score and aggregate (module docstring); returns the summary written to ``<out>/<cell>.json``."""
    first = configs[0]
    data = PreparedDataset(data_root, first.dataset)
    units: dict[str, dict[tuple, dict]] = {}
    for config in configs:
        units[config.name] = {}
        for seed in seeds or config.seeds:
            for fold in folds or config.folds:
                rows = fold_rows(config, data, weights, seed, fold, out, salts=salts, device=device, log=log)
                for salt, held in rows.items():
                    units[config.name][(seed, fold, salt)] = {rule: unit_values(config, held, rule)
                                                              for rule in rules_of(config)}
    columns, joined = combine(configs, units)
    cell = summarise(configs, joined, columns)
    name = first.cell if len(configs) > 1 else first.name
    spec = first.evaluate
    method = "ViMesaNet-IC" if spec.phase_fusion else MODEL_LABEL
    pf = " + PF" if spec.phase_fusion else ""
    labels = {rule: f"{method}, {spec.form}{pf} + {rule}" for rule in cell}
    table = results_table({labels[rule]: dict(value["classes"], mean=value["mean"]) for rule, value in cell.items()},
                          columns)
    summary = dict(cell=name, title=first.title, configs=[c.name for c in configs], dataset=first.dataset,
                   evaluate=spec.record(), columns=list(columns), cell_value=cell,
                   units=[dict(seed=k[0], fold=k[1], salt=k[2], values=v) for k, v in sorted(joined.items())],
                   table=table)
    target = Path(out) / "pf" if spec.phase_fusion else Path(out)
    target.mkdir(parents=True, exist_ok=True)
    (target / f"{name}.json").write_text(json.dumps(summary, indent=1) + "\n")
    (target / f"{name}.md").write_text((f"{first.title}\n\n" if first.title else "") + table)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", nargs="+", required=True,
                    help="a configuration of configs/fewshot (strict Setting 2: both groups)")
    ap.add_argument("--data-root", default="data", help="the prepared root (default: data)")
    ap.add_argument("--weights", default="weights", help="the released weights (release layout) or a training root")
    ap.add_argument("--out", default="results", help="output folder (default: results)")
    ap.add_argument("--seeds", type=int, nargs="+", help="default: the configuration's")
    ap.add_argument("--folds", type=int, nargs="+", help="default: the configuration's")
    ap.add_argument("--salts", type=int, nargs="+", help="default: the configuration's")
    ap.add_argument("--form", help="adaptation form instead of the configuration's (tt, vt, zero, ...)")
    ap.add_argument("--rule", help="decision rule instead of the configuration's (ges, t0, eet)")
    ap.add_argument("--phase-fusion", action="store_true",
                    help="Apply the five paired views after adaptation. Write scores under <out>/pf.")
    ap.add_argument("--device", default="auto", help="auto, cpu or cuda[:k]")
    ap.add_argument("--threads", type=int, help="CPU threads")
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                    help="change an evaluation option (adaptation.steps=100) or, with its section, another one "
                         "(train.size=128)")
    a = ap.parse_args(argv)
    overrides = [item if item.split("=", 1)[0].split(".")[0] in TOP_FIELDS else f"evaluate.{item}"
                 for item in a.overrides]
    overrides += [f"evaluate.form={a.form}"] if a.form else []
    overrides += [f"evaluate.rule={a.rule}"] if a.rule else []
    if a.phase_fusion:
        overrides.append("evaluate.phase_fusion=true")
    configs = [load_config(path, overrides) for path in a.config]
    if a.threads:
        torch.set_num_threads(a.threads)
    summary = evaluate(configs, data_root=a.data_root, weights=a.weights, out=a.out, seeds=a.seeds, folds=a.folds,
                       salts=a.salts, device=_device(a.device), log=lambda line: print(line, flush=True))
    print(("\n" + summary["title"] if summary["title"] else "") + "\n\n" + summary["table"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
