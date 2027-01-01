# ViMesaNet

Code and weights for **ViMesaNet: Hierarchical Mesa-Layer Vision Backbone with In-Context Ridge Regression for
Few-Shot Medical Image Segmentation**. The weights are in the Hugging Face model repository
[mfazrinizar/ViMesaNet](https://huggingface.co/mfazrinizar/ViMesaNet), the supplementary material in
[docs/supplementary.pdf](docs/supplementary.pdf).

ViMesaNet is a hierarchical vision backbone built on the Mesa layer of MesaNet. Its spatial operator, ViMesa, reads a
feature map along two opposite raster scans; in each, every token takes the prediction of a forgetting-weighted ridge
regression of the values on keys up to and including that token, solved with three conjugate-gradient steps, and the
two reads are averaged. ViMesaNet-T, -S and -B are pretrained on ImageNet-1k. ViMesaNet-IC, the few-shot segmentation
model, adds a ridge-regression read of the support at every stage of a ViMesaNet-S trunk: the labelled support feature
map forms a fixed-size state, solved exactly and read at the query's tokens, with leave-one-out re-weighting of the
support and a second, transductive pass. It is trained on self-supervised supervoxel episodes. At test time the parts not taken from
the ImageNet backbone are adapted on episodes built from the protocol's support slices (TT). Phase fusion (PF)
averages the aligned logits of five support and query views. GES then thresholds the fused map using the original
query slice.

## Architecture

![(a) ViMesaNet-IC: a ViMesaNet-S trunk shared by the support and the query, a ridge-regression read at every stage and the decoder. (b) ViMesaBlock. (c) ViMesa with six heads, forward and reverse scans and three conjugate-gradient steps](docs/architecture.png)

The example slices are from [CHAOS](https://doi.org/10.5281/zenodo.3431873) (CC BY-NC-SA 4.0).

| model | channels | blocks | heads | parameters | top-1, 224 px | top-1, 256 px |
|---|---|---|---|---|---|---|
| ViMesaNet-T | 48, 96, 192, 384 | 2, 2, 4, 2 | 4 | 5.40 M | 77.66 | 78.56 |
| ViMesaNet-S | 72, 144, 288, 576 | 2, 2, 8, 2 | 6 | 15.91 M | 81.65 | 82.17 |
| ViMesaNet-B | 96, 192, 384, 768 | 2, 2, 12, 2 | 8 | 34.99 M | 82.07 | 82.48 |
| ViMesaNet-S-IC | ViMesaNet-S trunk, one channel, output stride 16 | | | 17.14 M | | |

Top-1 accuracy (%) is on the ImageNet-1k validation images with a crop ratio of 0.875. Parameters leave out the
classifier layer, which the released files do not hold (5.78, 16.49 and 35.76 M with it). Accuracy on a small held-out
part of the training images selected the final weights for ViMesaNet-S and the moving average for T and B.

- **ViMesaNet** (`vimesanet.models.backbone`): a convolutional stem to stride 4; stage 1 of convolutional blocks; one
  convolutional block and ViMesaBlocks in stage 2, ViMesaBlocks in stages 3 and 4, alternating between the row pair and
  the column pair of scan directions. A ViMesaBlock is a pre-norm residual block of a ViMesa mixer (key width 16 per
  head, value width 64 in stages 3 and 4) and a convolutional SwiGLU feed-forward network.
- **ViMesaNet-IC** (`vimesanet.models.ic`): the trunk takes one-channel slices, adds a stride-1 stem branch and keeps
  stride 16 in stage 4 (run on the four polyphase sub-grids of its input). A ridge-regression support read at the end
  of every stage conditions the query's feature map; an FPN decoder that also reads the stem's stride-2 and stride-1
  maps predicts the mask.

## Results

Mean Dice (%) over five folds with one labelled scan, with support adaptation, phase fusion and GES (seed 2104; strict
Setting 2 averages three adaptation draws):

| benchmark | Setting 1 | Setting 2, lenient | Setting 2, strict |
|---|---|---|---|
| Abd-MRI | 89.04 | 88.75 | 84.40 |
| Abd-CT | 88.33 | 86.96 | 79.82 |
| Card-MRI | 85.92 | | |

Transfer in Setting 1 reaches 87.57 from Abd-CT to Abd-MRI and 85.47 from Abd-MRI to Abd-CT.

## Install

Python 3.10 or later and PyTorch 2.4 or later (a CUDA GPU for training).

```bash
pip install -e .            # torch, numpy, scipy, safetensors, PyYAML
pip install -e ".[data]"    # adds SimpleITK, nibabel, pydicom and Pillow to prepare the datasets
pip install -e ".[hub]"     # adds huggingface_hub to download the released weights
pip install -e ".[xla]"     # adds torch_xla for Cloud TPU execution
pip install -e ".[dev]"     # adds pytest and ruff; run the tests with `pytest`
```

## Code layout

```
src/vimesanet/
├── ops/            the Mesa recurrence (scan and chunked executions), conjugate gradient, the exact ridge solve
├── layers/         normalisations, feed-forward networks, stochastic depth, convolutional blocks
├── models/         ViMesa, ViMesaBlock, the ViMesaNet backbones, the support read, ViMesaNet-IC, the registry
├── backends/       Cloud TPU execution (torch_xla)
├── data/           dataset preparation, loading and normalisation, folds, settings, supervoxels, cross-scan pairs,
│                   augmentation, GIN-IPA and the training episodes
├── training/       training of ViMesaNet-IC: configuration, loop, optimiser, moving average, checkpoints, loss
├── adaptation/     test-time support adaptation: seeds, episodes, forms, trajectory
├── evaluation/     protocols, scoring, decision rules (t0, GES), Dice aggregation and results tables
├── weights.py      loading and saving weights
├── hub.py          the released files: names, manifest, checked downloads
└── cli/            the vimesanet-* commands, thin wrappers over the packages above
configs/fewshot/    one configuration per cell (strict Setting 2: per test group)
configs/imagenet/   the configurations of the three backbones
docs/               data, reproduction, numerical reproducibility, released weights, the supplementary material
tools/              the manifest writer used for a release
tests/              unit tests (pytest) and equivalence tests against the released models
weights/            MANIFEST.json, and the downloaded weights
```

## Data

| benchmark | dataset | scans | classes |
|---|---|---|---|
| Abd-MRI | CHAOS T2-SPIR (CHAOST2), release v1.03 | 20 | liver, right kidney, left kidney, spleen |
| Abd-CT | Synapse multi-organ CT / BTCV (SABS) | 30 | liver, right kidney, left kidney, spleen |
| Card-MRI | MS-CMRSeg 2019 bSSFP (CMR) | 35 | LV-MYO, LV-BP, RV |

```bash
vimesanet-prepare chaost2 CHAOS_Train_Sets.zip --out data      # also: sabs RawData.zip, cmr <preprocessed volumes>
vimesanet-supervoxels CHAOST2 --data-root data                 # the pseudo-labels training reads
```

[docs/data.md](docs/data.md) gives the sources and versions, the preparation of every dataset, the folds and settings
and the supervoxel artefact of every configuration. No dataset is distributed with this repository.

## Weights

The weights are in the Hugging Face model repository
[mfazrinizar/ViMesaNet](https://huggingface.co/mfazrinizar/ViMesaNet):

| files | content |
|---|---|
| `imagenet/vimesanet_{t,s,b}_in1k_e300.safetensors` | ViMesaNet-T, -S and -B trained on ImageNet-1k |
| `fewshot/<configuration>/vimesanet_s_ic_<configuration>_seed<seed>_fold<fold>.safetensors` | the moving-average weights of every run of the Abd-MRI, Abd-CT and Card-MRI configurations (Setting 1, Setting 2 lenient, Setting 2 strict per group): seeds 2104, 2105, 2106 on folds 0-4; the cross-domain cells use the Setting 1 models |

```bash
vimesanet-weights download --imagenet              # to weights/imagenet/
vimesanet-weights download --run chaost2_s1        # the 15 models of a configuration, to weights/fewshot/chaost2_s1/
vimesanet-weights download --all                   # every file, 9.5 GB
vimesanet-weights verify                           # every file under weights/ against weights/MANIFEST.json
```

`weights/MANIFEST.json` lists every file with its SHA-256, the SHA-256 of its tensors, its configuration, cell, seed,
fold, training steps and the hardware it was trained on; a download is kept only when its hash matches. See
[docs/weights.md](docs/weights.md).

## Evaluate the released models

```bash
# TT, PF and GES on five folds. Outputs are under results/pf/.
vimesanet-evaluate --config configs/fewshot/chaost2_s1.yaml --data-root data --weights weights --seeds 2104 --phase-fusion

# strict Setting 2 (both groups together), all five folds on a GPU
vimesanet-evaluate --config configs/fewshot/sabs_strict_lower.yaml configs/fewshot/sabs_strict_upper.yaml \
    --seeds 2104 --phase-fusion --device cuda

# Cross-modality transfer from Abd-CT to Abd-MRI
vimesanet-evaluate --config configs/fewshot/ct2mri.yaml --seeds 2104 --phase-fusion

# Single-view baseline without adaptation at zero
vimesanet-evaluate --config configs/fewshot/chaost2_s1.yaml --form zero --rule t0 --out results/zero
```

From Python, on slices normalised as the model reads them (`vimesanet.data.PreparedDataset.volumes`):

```python
from vimesanet.adaptation import adapt, adaptation_seed, adapted, support_key
from vimesanet.evaluation import decide, phase_logits
from vimesanet.weights import load_model

model = load_model("weights/fewshot/chaost2_s1/vimesanet_s_ic_chaost2_s1_seed2104_fold0.safetensors")
slices = [(image, mask) for image, mask in support]      # the class's support slices, [H, W] float32 each
own = 0                                                  # the support slice that reads the queries
image, mask = slices[own][0][None], slices[own][1][None]
result = adapt(model, slices, own, "tt", seed=adaptation_seed(support_key(image, mask)))
with adapted(model, result):
    logits = phase_logits(model, image, mask, queries)    # queries [N, H, W] -> logits [N, H, W]
masks = [decide("ges", logit, query)[0] for logit, query in zip(logits, queries)]
```

## Reproduce

For the main comparisons, use `--seeds 2104 --phase-fusion` on all five folds. Omitting
`--phase-fusion` gives the single-view control. The three-run sensitivity analysis includes
the same 2104 runs. See [reproduction details](docs/reproduce.md).

```bash
vimesanet-weights download --imagenet                                    # the trunk's initialisation
vimesanet-train --config configs/fewshot/chaost2_s1.yaml --seeds 2104
vimesanet-evaluate --config configs/fewshot/chaost2_s1.yaml --weights runs --seeds 2104 --phase-fusion

# strict Setting 2: one configuration per group, scored together
vimesanet-train --config configs/fewshot/chaost2_strict_lower.yaml --seeds 2104
vimesanet-train --config configs/fewshot/chaost2_strict_upper.yaml --seeds 2104
vimesanet-evaluate --config configs/fewshot/chaost2_strict_lower.yaml configs/fewshot/chaost2_strict_upper.yaml \
    --weights runs --seeds 2104 --phase-fusion
```

The recipe of every cell is the same: batches of 8 episodes, AdamW at 6e-4 for the new parts and 6e-5 for the
ImageNet-initialised trunk, a warm-up and cosine schedule, a moving average of the weights that is the evaluated
model; 12,500 steps, except strict Setting 2 (the lengths in its configurations). Training needs a GPU for the batch of
8 (`--microbatch` fits it on smaller devices). [docs/reproduce.md](docs/reproduce.md) describes every cell, the training
and evaluation steps and the resources; [docs/reproducibility.md](docs/reproducibility.md) describes what reproduces bit
for bit and the equivalence tests against the released models.

## License

ViMesaNet is released under the Apache License 2.0 (`LICENSE`), Copyright 2027 M. Fazri Nizar.

The data preparation, augmentation, folds and evaluation protocols are adapted from
[SSL-ALPNet](https://github.com/cheng-01037/Self-supervised-Fewshot-Medical-Image-Segmentation) and
[ADNet](https://github.com/sha168/ADNet) (MIT), with fold sets and the lenient exclusion from
[CAT-Net](https://github.com/hust-linyi/CAT-Net) (Apache-2.0); the supervoxels re-implement ADNet's extension of the
Felzenszwalb segmentation of [scikit-image](https://github.com/scikit-image/scikit-image) (BSD-3-Clause); the chunked
Mesa execution adapts the chunked scan of [Mamba](https://github.com/state-spaces/mamba) (Apache-2.0). Each adapted file
keeps the notices of its sources. `NOTICE` lists every adapted work with its copyright, its license and the files that
use it, credits the works restated without their code, and includes the license texts of the works not under
Apache-2.0. The datasets remain under their providers' terms.
