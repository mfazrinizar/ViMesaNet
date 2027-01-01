# Weight layout and verification

The weights are safetensors files in the Hugging Face model repository
[mfazrinizar/ViMesaNet](https://huggingface.co/mfazrinizar/ViMesaNet) (`vimesanet.hub.HF_REPO`). Each file holds the
model's state dict and, as metadata, the model class, its configuration and the SHA-256 of its tensors, so
`vimesanet.weights.load_model` rebuilds the model from the file alone.

## Layout

```
imagenet/vimesanet_{t,s,b}_in1k_e300.safetensors
fewshot/<name>/vimesanet_s_ic_<name>_seed<seed>_fold<fold>.safetensors
```

- `imagenet/`: ViMesaNet-T, -S and -B trained on ImageNet-1k (RGB input, output stride 32, no classifier head). The
  ViMesaNet-S file initialises the trunk of every few-shot model (`vimesanet.weights.load_imagenet_backbone` sums the
  first convolution over its three input channels for the one-channel trunk).
- `fewshot/`: the final moving-average weights of every run of the configurations `chaost2_s1`, `sabs_s1`,
  `chaost2_lenient`, `sabs_lenient`, `chaost2_strict_lower`, `chaost2_strict_upper`, `sabs_strict_lower`,
  `sabs_strict_upper` and `cmr`: seeds 2104, 2105 and 2106 on folds 0-4. The cross-domain cells read the Setting 1
  models. The folder holds 135 files of 69 MB.

No medical image or label is distributed with the weights; the datasets remain under their providers' terms.

## Downloading and checking

```bash
pip install -e ".[hub]"
vimesanet-weights list
vimesanet-weights download --imagenet
vimesanet-weights download --run chaost2_s1 --run sabs_s1
vimesanet-weights download --all        # every file, 9.5 GB
vimesanet-weights verify
```

Files go to `weights/<release path>`, the layout `vimesanet-train --weights` and `vimesanet-evaluate --weights` read. A
download is kept only when its SHA-256 equals the manifest's. From Python:

```python
from vimesanet import hub
from vimesanet.weights import load_model

entry = hub.find(hub.read_manifest(), "vimesanet_s_ic_chaost2_s1_seed2104_fold0.safetensors")
model = load_model(hub.download(entry, "weights"), sha256=entry["sha256"])
```

## The manifest

`weights/MANIFEST.json` (also `MANIFEST.json` in the model repository) is a JSON list with one entry per file:

| field | content |
|---|---|
| `file` | the release path |
| `bytes`, `sha256` | the file's size and SHA-256 |
| `state_sha256` | the SHA-256 of the tensors (`vimesanet.weights.state_sha256`: names, dtypes, shapes and bytes in name order), independent of the file encoding |
| `model`, `config` | the model class and its configuration, as stored in the file |
| `weights` | `ema` (the final moving average) or `raw` |
| `cell`, `group` | the cell (`imagenet` for the backbones) and the strict Setting 2 group (`lower`, `upper` or null) |
| `seed`, `fold`, `steps` | the run's seed, fold and training steps (null for the backbones) |
| `trained_on` | the hardware the run was trained on: `TPU v5e`, `TPU v6e` or `NVIDIA T4` |

`tools/write_manifest.py` writes the manifest from the folder that is uploaded as the model repository: it checks every
name against the layout, the tensors against their recorded hash and the few-shot steps against the configurations,
and writes the list sorted by release path.
