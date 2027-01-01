# Data

The few-shot models read prepared volumes: one NIfTI image and label per scan, axial slices of 256 x 256 pixels (SABS:
257 x 257, read through a 256 x 256 crop). `vimesanet-prepare` builds them from the public releases, and
`vimesanet-supervoxels` builds the supervoxel pseudo-labels that training reads. No dataset, prepared volume or
supervoxel file is distributed with this repository; each dataset remains under its provider's terms.

```bash
pip install -e ".[data]"     # SimpleITK, nibabel, pydicom, Pillow
```

## Datasets

| benchmark | dataset name | release | scans | classes (label value) |
|---|---|---|---|---|
| Abd-MRI | `CHAOST2` | CHAOS challenge, T2-SPIR series of `CHAOS_Train_Sets.zip`, release **v1.03** ([Zenodo record 3431873](https://zenodo.org/records/3431873)) | 20 | liver (1), right kidney (2), left kidney (3), spleen (4) |
| Abd-CT | `SABS` | Synapse multi-organ CT (BTCV, Multi-Atlas Labeling Beyond the Cranial Vault): `RawData.zip` from [Synapse](https://www.synapse.org/#!Synapse:syn3193805/wiki/217789) (account required), the 30 labelled training scans | 30 | liver (6), right kidney (2), left kidney (3), spleen (1) |
| Card-MRI | `CMR` | MS-CMRSeg 2019, bSSFP sequence, provided under the challenge's data access agreement, in the preprocessed form of the ADNet line (`image_<id>.nii.gz`, `label_<id>.nii.gz`) | 35 | LV-MYO (1), LV-BP (2), RV (3) |

CHAOS must be release v1.03: the earlier release differs in the labels of patient 38. `vimesanet-prepare` checks the
archive's MD5 against v1.03's and names the first release when it is given.

## Preparation

```bash
vimesanet-prepare chaost2 CHAOS_Train_Sets.zip --out data
vimesanet-prepare sabs RawData.zip --out data
vimesanet-prepare cmr <folder or archive of the preprocessed Card-MRI volumes> --out data
```

| dataset | steps (`vimesanet.data.prepare`, after the preprocessing notebooks of SSL-ALPNet) |
|---|---|
| CHAOST2 | per patient, the T2-SPIR DICOM slices and label PNGs in file-name order; intensities clipped at the 99.5th percentile; resampled to 1.25 x 1.25 x 7.70 mm (image linear, labels nearest neighbour); centre crop or pad to 256 x 256 |
| SABS | intensities clipped to [-125, 275] HU and scaled to [0, 255]; a 32-pixel border cut; in-plane resampling by 1.75 (labels per class, linear); scans renumbered 0-29 in file order (the manifest keeps the original ids) |
| CMR | images copied; labels 200, 500, 600 mapped to 1, 2, 3 |

The result, with the supervoxel artefacts of the next section beside it:

```
data/
├── CHAOST2/chaos_MR_T2_normalized/   image_<id>.nii.gz, label_<id>.nii.gz, classmap_1.json, manifest.json
├── SABS/sabs_CT_normalized/
├── CMR/cmr_MR_normalized/
└── supervoxels/                       supervoxels_<dataset>[_strict_<group>].npz
```

`classmap_1.json` lists, per class and scan, the slices holding the class; `manifest.json` records every file's size
and SHA-256.

## How a scan is read

- **Intensities.** MR volumes (CHAOST2, CMR), and a CT volume scored by a model trained on MR, are z-scored per volume
  in float32. In-domain CT uses the mean and standard deviation of the fold's training scans. Every sum is taken in a
  pinned order (`vimesanet.data.normalize`), so the inputs do not depend on the installed NumPy version.
- **Folds.** Five folds over the id-sorted scans. CHAOST2 and SABS train on the SSL-ALPNet folds (15 and 23 training
  scans); the ADNet-line folds (support at index 2 of each fold) hold out the same scans and are used to score Setting
  1, the lenient setting and the cross-domain cells. CMR trains and is scored on the ADNet-line folds (27 training
  scans).
- **Settings** (`vimesanet.data.settings`). Setting 1 trains on every slice of the training scans and reads no label.
  Strict Setting 2 (the SSL-ALPNet rule) removes every training slice holding a class of the test group (`lower`: the
  kidneys; `upper`: liver and spleen), one model per group. Lenient Setting 2 removes only the slices holding all four
  organs, one model for the four.

## Supervoxels

Training episodes are labelled by 3-D supervoxels of the training scans (`vimesanet.data.supervoxels`): a 3-D
Felzenszwalb segmentation (scale 1, sigma 0, minimum size 5,000 voxels, the voxel spacing from the NIfTI header),
restricted to the body of each slice. In strict Setting 2 each run of consecutive admissible slices is segmented on its
own, excluded slices carry no supervoxel, and the minimum size of a short run is scaled down
(`vimesanet.data.supervoxels.STRICT_RULES`).

| artefact | command | configurations |
|---|---|---|
| `supervoxels_chaost2.npz` | `vimesanet-supervoxels CHAOST2` | `chaost2_s1`, `chaost2_lenient` |
| `supervoxels_chaost2_strict_lower.npz` | `vimesanet-supervoxels CHAOST2 --group lower` | `chaost2_strict_lower` |
| `supervoxels_chaost2_strict_upper.npz` | `vimesanet-supervoxels CHAOST2 --group upper` | `chaost2_strict_upper` |
| `supervoxels_sabs.npz` | `vimesanet-supervoxels SABS` | `sabs_s1`, `sabs_lenient` |
| `supervoxels_sabs_strict_lower.npz` | `vimesanet-supervoxels SABS --group lower` | `sabs_strict_lower` |
| `supervoxels_sabs_strict_upper.npz` | `vimesanet-supervoxels SABS --group upper` | `sabs_strict_upper` |
| `supervoxels_cmr.npz` | `vimesanet-supervoxels CMR --from-folder <supervoxels_1000>` | `cmr` |

The Card-MRI models train on the supervoxels distributed with the ADNet line's preprocessed Card-MRI volumes (folder
`supervoxels_1000`, files `super*_<id>.nii.gz`); `--from-folder` converts them into the artefact format.

An artefact is a zip of a manifest and one int32 array per scan. Its data hash, printed by `vimesanet-supervoxels`,
identifies the supervoxels independently of the zip encoder; for the full-volume CHAOST2 and SABS supervoxels it is
compared with that of ADNet's released supervoxels. The generation orders graph edges with NumPy's sort, whose tie
order differs between NumPy's AVX2 and AVX-512 kernels; the released supervoxels are those of the AVX2 path. On a
CPU with AVX-512, `vimesanet-supervoxels` stops and prints the command with those kernels disabled
(`NPY_DISABLE_CPU_FEATURES`).

The cross-scan pairs of the training episodes (`vimesanet.data.cross_scan`) are built from the images and supervoxels
when a run starts; they need no file.
