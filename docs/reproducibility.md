# Numerical reproducibility

## On a CPU: bit for bit

Every random draw has a fixed source. The weights are built after `torch.manual_seed(seed)`; each training episode
draws from its own generators `RandomState([seed, stream, episode])`, so an episode is a function of the data, the
supervoxels, the seed and its index; stochastic depth draws from torch's generator, whose state a checkpoint keeps. A
test-time adaptation draws from seeds derived from the support slice itself (its float32 bytes and its mask) and the
salt (`vimesanet.adaptation.seeds`). With the same software and the same number of threads, a CPU run therefore
reproduces bit for bit: a training run, the same run stopped and resumed from a checkpoint, an adaptation and the
scores of a fold.

Three things change the bits on a CPU:

- **The thread count.** Floating-point reductions are split across threads. Fix it with `--threads` (or
  `torch.set_num_threads`) when comparing runs.
- **The software versions.** torch kernels change between releases; the summation order of NumPy's full-array
  reductions changed in NumPy 2.3. Because the adaptation seeds hash the normalised support slice, a last-bit change in
  a volume's mean would change every adaptation draw. The normalisation and the other NumPy reductions of the data path
  therefore sum in a pinned order (`vimesanet.data.normalize.pinned_sum`, the order of NumPy 1.x to 2.2), independent
  of the installed NumPy.
- **The supervoxel generation** follows NumPy's AVX2 sort kernel; on a CPU with AVX-512, generate with those kernels
  disabled (docs/data.md). The data hash of an artefact identifies its content.

## Across devices and executions: within the variation between draws

The released models were trained on Cloud TPU or on NVIDIA T4 GPUs; the manifest records each file's hardware
(`trained_on`). On a TPU the Mesa recurrence runs in its chunked form and the support reads solve on the
device (`vimesanet.backends.xla`); the T4 runs accumulated each batch of 8 over two microbatches of 4. These executions
compute the same quantities in another summation order, so their bits differ from a CPU run: the chunked and the scan
Mesa recurrence agree up to rounding, and a microbatched step equals the full batch up to rounding. A 200-step
adaptation carries such differences forward. Scores computed with another device, execution or thread count than the
reported ones therefore agree with them within the variation between adaptation draws (the salts), not bit for bit.

## The equivalence tests

`tests/equivalence/` checks this implementation against golden outputs of the implementation that produced the
released models (`tests/fixtures/equivalence_golden.json`): the ImageNet backbones, the few-shot model's evaluation and
training passes, the supervoxels, cross-scan pairs and training episodes of CHAOST2, one training step, the scores of
one fold, a test-time adaptation and the decision rules. Values taken from the medical images and labels (slice
indices, pixel counts, per-slice tallies, support keys) are stored as SHA-256 hashes, and the model's logits on them as
moments. In the environment recorded in the fixture (torch version and thread count) the checks are bitwise; elsewhere
they compare within tolerances. The tests are skipped unless their inputs are given:

| variable | input |
|---|---|
| `VIMESANET_IMAGENET_DIR` | the folder of `vimesanet_{t,s,b}_in1k_e300.safetensors` |
| `VIMESANET_FEWSHOT_WEIGHTS` | the released model `fewshot/chaost2_strict_upper/vimesanet_s_ic_chaost2_strict_upper_seed2104_fold0.safetensors` |
| `VIMESANET_DATA_ROOT` | the prepared root holding `CHAOST2/chaos_MR_T2_normalized` |
| `VIMESANET_SUPERVOXELS_DIR` | `supervoxels_chaost2.npz`, `supervoxels_chaost2_strict_lower.npz`, `supervoxels_chaost2_strict_upper.npz` |
| `VIMESANET_FULL=1` | also the 200-step adaptation and every CHAOST2 supervoxel volume |

```bash
VIMESANET_IMAGENET_DIR=weights/imagenet VIMESANET_DATA_ROOT=data \
VIMESANET_FEWSHOT_WEIGHTS=weights/fewshot/chaost2_strict_upper/vimesanet_s_ic_chaost2_strict_upper_seed2104_fold0.safetensors \
VIMESANET_SUPERVOXELS_DIR=data/supervoxels pytest tests/equivalence
```
