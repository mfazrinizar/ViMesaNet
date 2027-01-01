# Reproducing the few-shot cells

Use `--seeds 2104 --phase-fusion` for the five-fold main comparison. The CLI defaults to a
single view. PF uses the same adapted weights for the native and horizontally reflected
inputs and three translations by eight pixels along one or both axes. The support image,
support mask and query undergo the same transform. We undo each transform and average logits
only where that view covers the original grid. GES uses these logits and the original slice.
The output directory for PF is `<out>/pf/`. Remove `--phase-fusion` for the single-view control.
The example commands read the prepared data (docs/data.md) and the released or trained weights
(docs/weights.md).

Strict Setting 2 uses the scan after each query block as support. The other benchmark
configurations use the third scan in each sorted test split. In that protocol, five patients
per dataset appear twice as queries. Fold means retain both assignments. The training
ablations have their own support assignment. The commands below report scan or pooled
metrics and do not reconstruct the separate slice-averaged table.

| configuration | cell | setting | training steps | protocol | salts | cell value |
|---|---|---|---|---|---|---|
| `chaost2_s1` | Abd-MRI | Setting 1 | 12,500 | EP1-ADNet | 0 | run |
| `sabs_s1` | Abd-CT | Setting 1 | 12,500 | EP1-ADNet | 0 | run |
| `chaost2_lenient` | Abd-MRI | Setting 2, lenient | 12,500 | EP1-ADNet | 0 | run |
| `sabs_lenient` | Abd-CT | Setting 2, lenient | 12,500 | EP1-ADNet | 0 | run |
| `chaost2_strict_lower`, `chaost2_strict_upper` | Abd-MRI | Setting 2, strict | 4,500 / 3,000 | EP1 | 0, 1, 2 | run, groups joined |
| `sabs_strict_lower`, `sabs_strict_upper` | Abd-CT | Setting 2, strict | 6,000 / 6,000 | EP1 | 0, 1, 2 | run, groups joined |
| `cmr` | Card-MRI | Setting 1 | 12,500 | EP1-ADNet | 0 | run |
| `ct2mri` | Abd-CT to Abd-MRI | cross-domain | `sabs_s1`'s runs | EP1-ADNet | 0 | pooled |
| `mri2ct` | Abd-MRI to Abd-CT | cross-domain | `chaost2_s1`'s runs | EP1-ADNet | 0 | pooled |

## Steps

```bash
# 1. data and supervoxels (docs/data.md)
vimesanet-prepare chaost2 CHAOS_Train_Sets.zip --out data
vimesanet-supervoxels CHAOST2 --data-root data

# 2. the ImageNet-1k ViMesaNet-S weights that initialise the trunk
vimesanet-weights download --imagenet

# 3. the five runs of a configuration (runs/<name>/seed<seed>/fold<fold>/final_ema.safetensors)
vimesanet-train --config configs/fewshot/chaost2_s1.yaml --seeds 2104

# 4. scoring and the cell (results/pf/<name>.md and .json)
vimesanet-evaluate --config configs/fewshot/chaost2_s1.yaml --weights runs --phase-fusion --seeds 2104
```

Strict Setting 2 trains the two groups separately and scores them together: the kidneys come from the `lower` runs,
liver and spleen from the `upper` runs of the same seed and fold.

```bash
vimesanet-supervoxels CHAOST2 --group lower
vimesanet-supervoxels CHAOST2 --group upper
vimesanet-train --config configs/fewshot/chaost2_strict_lower.yaml --seeds 2104
vimesanet-train --config configs/fewshot/chaost2_strict_upper.yaml --seeds 2104
vimesanet-evaluate --config configs/fewshot/chaost2_strict_lower.yaml configs/fewshot/chaost2_strict_upper.yaml \
    --weights runs --phase-fusion --seeds 2104
```

The cross-domain cells score the Setting 1 runs of the other dataset on the target dataset's ADNet-line folds (the
model of fold k reads target fold k):

```bash
vimesanet-evaluate --config configs/fewshot/ct2mri.yaml --weights runs --phase-fusion --seeds 2104     # needs runs/sabs_s1
vimesanet-evaluate --config configs/fewshot/mri2ct.yaml --weights runs --phase-fusion --seeds 2104     # needs runs/chaost2_s1
```

`--seeds` and `--folds` select runs for both commands; `vimesanet-train --set KEY=VALUE` and `vimesanet-evaluate --set
KEY=VALUE` change an option of the configuration (`--set steps=6000`, `--set adaptation.steps=100`).

## Training

One run (`vimesanet.training`): batches of 8 episodes; AdamW (betas 0.9 / 0.999, weight decay 0.05) at 6e-4 for the
support reads, the decoder and the stride-1 stem branch and 6e-5 for the ImageNet-initialised trunk; a linear warm-up
over `steps // 20` steps, then a cosine to zero; the global gradient norm clipped at 1; a moving average of the weights
with decay `min(0.999, (1 + t) / (10 + t))` after step `t`. The loss is binary cross-entropy plus soft Dice, averaged
over the two transductive passes. The final moving average, `final_ema.safetensors`, is the evaluated model; there is
no checkpoint selection and no in-training evaluation.

An episode pairs a support and a query slice from the fold's training scans, labelled by one supervoxel: a same-scan
pair of adjacent or more distant slices, a pair from two scans matched by the label-free cross-scan rule, or an absent
episode whose query lies beyond the supervoxel's extent with an empty target; each side is augmented and, with
probability 0.5, replaced by a GIN-IPA view. The settings are the `episodes` section of a configuration.

A run writes a checkpoint every 500 steps and continues from it when started again.

## Evaluation

For each class and each support slice that the protocol hands over, TT adapts the support reads, the decoder and the
stride-1 stem branch on episodes built from the class's support slices of the support scan only: 200 AdamW steps at
3e-4, each averaging the gradients of a cross-slice episode and of the same construction with a tissue-signal view.
The model then reads the query slices of that support with the trained weights moved three quarters of the way to the
moving average (decay 0.97) of the adapted weights at step 200, and the trained weights are restored. No query image
or label enters an adaptation. Each slice is decided with GES, a threshold chosen from the slice's own logits and edges
(`vimesanet.evaluation.decoding`). The `evaluate` section of a configuration holds these settings; `--form vt`
selects the size-view alternative of TT, `--form zero` reads the trained weights without adaptation, and `--rule t0`
decides `logits > 0`.

A row's Dice is `2 TP / (predicted + class pixels)` over the scored slices of one query scan. The cell value
(`vimesanet.evaluation.metrics`):

- **run**: per class the mean over the fold's query scans, then the mean over the classes; for strict Setting 2 the
  kidneys from the `lower` run and liver and spleen from the `upper` run;
- **pooled** (cross-domain): per class the tallies pooled over the fold's query scans, then the mean over the classes;
- per (seed, fold) the mean over the salts, then the mean over the selected pairs. The strict
  CT sensitivity analysis uses `--seeds 2104 2105 2106` for 15 pairs including the five primary
  runs. Use a separate output root to retain both summaries.

## Resources

A training step on a CPU takes about 3.1 GB of memory at batch 1 and 5.2 GB at batch 2. The batch of 8 of the
configurations needs a GPU; on a CPU, `--microbatch 1` or `--microbatch 2` keeps the activation memory at that of the
smaller batch, with the same step up to the summation order. Scoring runs one 200-step adaptation at batch 1 per
class and support slice of each fold; `--device cuda` runs it on a GPU.
`docs/reproducibility.md` describes which results reproduce bit for bit.
