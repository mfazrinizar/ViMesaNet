# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# Modified from SSL-ALPNet (https://github.com/cheng-01037/Self-supervised-Fewshot-Medical-Image-Segmentation)
# Copyright (c) 2020 Cheng. Licensed under the MIT License.
# ------------------------------------------------------------------------
"""Preparation of the prepared volumes from the public raw releases (``pip install vimesanet[data]``: SimpleITK,
pydicom, Pillow).

=========  ==================================================  ===============================================
dataset    raw release                                         preparation
=========  ==================================================  ===============================================
CHAOST2    CHAOS challenge training set (``CHAOS_Train_        T2-SPIR series: DICOM slices and PNG labels;
           Sets.zip``, Zenodo record 3431873)                  intensities clipped at the 99.5th percentile;
                                                               resampled to 1.25 x 1.25 x 7.70 mm (image
                                                               linear, labels nearest); centre crop or pad to
                                                               256 x 256
SABS       Synapse multi-organ CT (BTCV) ``RawData.zip``       clipped to [-125, 275] HU and min-max scaled to
           (the 30 labelled training scans)                    [0, 255]; a 32-pixel border cut; in-plane
                                                               resampling by 1.75 (257 x 257 slices; labels
                                                               per-class linear); scans re-indexed 0-29 in
                                                               file order
CMR        MS-CMRSeg 2019 bSSFP, as preprocessed by the        images copied; labels 200 / 500 / 600 mapped to
           ADNet line (``image_<id>.nii.gz``,                  1 (LV-MYO) / 2 (LV-BP) / 3 (RV)
           ``label_<id>.nii.gz``)
=========  ==================================================  ===============================================

Each scan is written as ``image_<id>.nii.gz`` and ``label_<id>.nii.gz`` in the dataset's folder, with the class-slice
index ``classmap_1.json`` (label name -> scan id -> the slices holding the class) and ``manifest.json`` (every file's
size and SHA-256). The steps follow the preprocessing notebooks of SSL-ALPNet, with these choices where a notebook
leaves the result open: CHAOS DICOM slices are read in the order of the label PNGs' file names, the volume is stored
with its rows reversed (the converter layout the notebooks assume) and the through-plane spacing is the distance of
the first two slices; CHAOS labels are resampled by nearest neighbour.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import shutil
import tarfile
import zipfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .datasets import CHAOST2, CMR, SABS, DatasetSpec
from .volumes import build_classmap

CHAOS_PNG_VALUES = {0: 0, 63: 1, 126: 2, 189: 3, 252: 4}
CHAOS_SPACING = (1.25, 1.25, 7.70)
HISTOGRAM_CUT = 0.5
CROP_SIZE = (256, 256)
SABS_WINDOW = (-125, 275)
SABS_BORDER = 32
CMR_LABELS = {200: 1, 500: 2, 600: 3}
MANIFEST = "manifest.json"

_CHAOS_MEMBER = re.compile(r"(?:^|/)MR/(\d+)/T2SPIR/(DICOM_anon|Ground)/([^/.][^/]*)\.(dcm|png)$")
_BTCV_IMAGE = re.compile(r"(?:^|/)Training/img/img(\d{4})\.nii\.gz$")
_BTCV_LABEL = re.compile(r"(?:^|/)Training/label/label(\d{4})\.nii\.gz$")
_CMR_IMAGE = re.compile(r"(?:^|/)image_(\d+)\.nii\.gz$")
_CMR_LABEL = re.compile(r"(?:^|/)label_(\d+)\.nii\.gz$")


def _sitk():
    try:
        import SimpleITK as sitk
    except ImportError as error:
        raise ImportError("preparing the datasets needs SimpleITK: pip install vimesanet[data]") from error
    return sitk


# ---------------------------------------------------------------------------------------------------------------------
# Array steps

def image_crop(volume: np.ndarray, crop_size: Sequence[int], centre: Sequence[int], padval: float = 0.0) -> np.ndarray:
    """The notebooks' crop of a ``[Y, X, Z]`` volume: a patch of ``crop + 1`` centred at ``centre`` (padded with
    ``padval``), cut to ``crop`` from its start; float64."""
    expanded = [x + 1 for x in crop_size] + [volume.shape[-1]]
    patch = np.ones(tuple(expanded)) * padval
    half = tuple(int(x * 1.0 / 2) for x in expanded)
    start, end = [0, 0], [0, 0]
    for dim in range(2):
        start[dim] = np.min([half[dim], centre[dim]])
        end[dim] = np.min([half[dim], volume.shape[dim] - centre[dim]])
    patch[half[0] - start[0]: half[0] + end[0], half[1] - start[1]: half[1] + end[1], ...] = \
        volume[centre[0] - start[0]: centre[0] + end[0], centre[1] - start[1]: centre[1] + end[1], ...]
    return patch[0: crop_size[0], 0: crop_size[1], :]


def centre_crop_slices(volume: np.ndarray, crop_size: Sequence[int] = CROP_SIZE, padval: float = 0.0) -> np.ndarray:
    """Crop or pad every axial slice of a ``[Z, Y, X]`` volume around ``(Y // 2, X // 2)`` (float64)."""
    return image_crop(volume.transpose(1, 2, 0), list(crop_size), [volume.shape[1] // 2, volume.shape[2] // 2],
                      padval).transpose(2, 0, 1)


def remap_chaos_labels(stack: np.ndarray) -> np.ndarray:
    """CHAOS ground-truth PNG values to class ids 0-4 (every scan holds all five values)."""
    values = {int(v) for v in np.unique(stack)}
    if values != set(CHAOS_PNG_VALUES):
        raise ValueError(f"CHAOS label values {sorted(values)}: expected {sorted(CHAOS_PNG_VALUES)}")
    out = np.zeros(stack.shape, dtype=np.uint8)
    for value, label in CHAOS_PNG_VALUES.items():
        out[stack == value] = label
    return out


# ---------------------------------------------------------------------------------------------------------------------
# SimpleITK steps

def _with_geometry(source, target):
    target.SetSpacing(source.GetSpacing())
    target.SetOrigin(source.GetOrigin())
    target.SetDirection(source.GetDirection())
    return target


def resample(image, spacing: Sequence[float], interpolator=None):
    """Resample to ``spacing`` keeping origin, direction and pixel type; size ``int(size * old / new + 1)``."""
    sitk = _sitk()
    flt = sitk.ResampleImageFilter()
    flt.SetInterpolator(sitk.sitkLinear if interpolator is None else interpolator)
    flt.SetOutputDirection(image.GetDirection())
    flt.SetOutputOrigin(image.GetOrigin())
    flt.SetOutputSpacing(list(spacing))
    size = np.array(image.GetSize()) * (np.array(image.GetSpacing()) * 1.0 / np.array(spacing))
    flt.SetSize([int(s + 1) for s in size])
    return flt.Execute(image)


def resample_labels_linear(label, spacing: Sequence[float], reference=None):
    """Per-label linear resampling: each value's mask resampled and rounded, later values overwriting earlier ones
    (float32)."""
    sitk = _sitk()
    values = sitk.GetArrayFromImage(label)
    out = None
    for index, value in enumerate(np.unique(values)):
        mask = sitk.GetImageFromArray(np.float32(values == value))
        mask.CopyInformation(label)
        resampled = resample(mask, spacing)
        current = np.rint(sitk.GetArrayFromImage(resampled)) * value
        if index == 0:
            out = current
        else:
            out[current == value] = value
    image = sitk.GetImageFromArray(out)
    image.SetSpacing(resampled.GetSpacing())
    if reference is not None:
        image.CopyInformation(reference)
    return image


@dataclass
class ChaosScan:
    """One CHAOS T2-SPIR series: DICOM pixels and label PNG values ``[Z, rows, cols]`` in file-name order, with the
    header geometry."""

    pid: str
    pixels: np.ndarray
    ground: np.ndarray
    positions: np.ndarray
    first_position: np.ndarray
    orientation: tuple[float, ...]
    pixel_spacing: tuple[float, float]


def _trailing_number(name: str) -> int:
    return int(re.search(r"(\d+)\.[A-Za-z]+$", Path(name).name.split("-")[-1]).group(1))


def chaos_members(names: Iterable[str]) -> dict[str, dict[str, list[str]]]:
    """``{patient: {"dicom": [...], "ground": [...]}}`` of the T2-SPIR members, sorted by the file names' trailing
    number and paired by stem."""
    out: dict[str, dict[str, list[str]]] = {}
    for name in names:
        match = None if "__MACOSX" in name else _CHAOS_MEMBER.search(name)
        if match:
            kind = "dicom" if match.group(2) == "DICOM_anon" else "ground"
            out.setdefault(match.group(1), {"dicom": [], "ground": []})[kind].append(name)
    for pid, entry in out.items():
        for kind in entry:
            entry[kind].sort(key=_trailing_number)
        if [Path(n).stem for n in entry["dicom"]] != [Path(n).stem for n in entry["ground"]]:
            raise ValueError(f"CHAOS patient {pid}: DICOM and label file names do not pair up")
    return dict(sorted(out.items(), key=lambda item: int(item[0])))


def read_chaos_scan(archive: zipfile.ZipFile, pid: str, members: Mapping[str, Sequence[str]]) -> ChaosScan:
    import pydicom
    from PIL import Image

    pixels, metas = [], []
    for name in members["dicom"]:
        ds = pydicom.dcmread(io.BytesIO(archive.read(name)))
        slope, intercept = ds.get("RescaleSlope"), ds.get("RescaleIntercept")
        if (slope is not None and float(slope) != 1.0) or (intercept is not None and float(intercept) != 0.0):
            raise ValueError("rescaled DICOM pixel data is not supported")
        pixels.append(ds.pixel_array)
        metas.append((tuple(float(v) for v in ds.ImagePositionPatient),
                      tuple(float(v) for v in ds.ImageOrientationPatient), tuple(float(v) for v in ds.PixelSpacing)))
    if len({m[1] for m in metas}) != 1 or len({m[2] for m in metas}) != 1:
        raise ValueError(f"CHAOS patient {pid}: the orientation or pixel spacing varies across slices")
    ground = np.stack([np.array(Image.open(io.BytesIO(archive.read(n)))) for n in members["ground"]])
    orientation = metas[0][1]
    normal = np.cross(np.asarray(orientation[:3]), np.asarray(orientation[3:6]))
    ipps = np.array([m[0] for m in metas], dtype=float)
    return ChaosScan(pid=str(pid), pixels=np.stack(pixels), ground=ground, positions=ipps @ normal,
                     first_position=ipps[0], orientation=orientation, pixel_spacing=metas[0][2])


def _float32(values: Iterable[float]) -> tuple[float, ...]:
    return tuple(float(np.float32(v)) for v in values)


def chaos_volumes(scan: ChaosScan):
    """The image and label SimpleITK volumes of a series: rows reversed, spacing (columns, rows, distance of the first
    two slices) and origin rounded to float32 as a NIfTI header stores them."""
    sitk = _sitk()
    steps = np.diff(scan.positions)
    if not (np.all(steps > 0) or np.all(steps < 0)):
        raise ValueError(f"CHAOS patient {scan.pid}: slice positions are not monotonic in file-name order")
    x_axis, y_axis = np.asarray(scan.orientation[:3]), np.asarray(scan.orientation[3:6])
    z_axis = np.cross(x_axis, y_axis) * (1.0 if scan.positions[-1] > scan.positions[0] else -1.0)
    origin = scan.first_position + (scan.pixels.shape[1] - 1) * scan.pixel_spacing[0] * y_axis
    direction = np.stack([x_axis, -y_axis, z_axis], axis=1)
    spacing = _float32((scan.pixel_spacing[1], scan.pixel_spacing[0], abs(steps[0])))
    image = sitk.GetImageFromArray(np.ascontiguousarray(np.flip(scan.pixels, axis=1)))
    image.SetSpacing(spacing)
    image.SetOrigin(_float32(origin))
    image.SetDirection(tuple(float(v) for v in direction.ravel()))
    label = sitk.GetImageFromArray(np.ascontiguousarray(np.flip(remap_chaos_labels(scan.ground), axis=1)))
    label.CopyInformation(image)
    return image, label


def prepare_chaos_scan(scan: ChaosScan):
    """One CHAOS scan: ``(image, label)`` SimpleITK volumes as written (module docstring)."""
    sitk = _sitk()
    image, label = chaos_volumes(scan)
    array = sitk.GetArrayFromImage(image)
    top = float(np.percentile(array, 100.0 - HISTOGRAM_CUT))
    array[array > top] = top
    clipped = _with_geometry(image, sitk.GetImageFromArray(array))
    resampled = resample(clipped, CHAOS_SPACING, sitk.sitkLinear)
    res = sitk.GetArrayFromImage(resampled)
    out_image = _with_geometry(resampled, sitk.GetImageFromArray(centre_crop_slices(res, CROP_SIZE, res.min())))
    res_label = sitk.GetArrayFromImage(resample(label, CHAOS_SPACING, sitk.sitkNearestNeighbor))
    out_label = _with_geometry(resampled, sitk.GetImageFromArray(centre_crop_slices(res_label, CROP_SIZE, 0)))
    return out_image, out_label


def prepare_sabs_scan(image, label):
    """One BTCV scan: ``(image, label)`` SimpleITK volumes as written (module docstring)."""
    sitk = _sitk()
    low, high = SABS_WINDOW
    array = sitk.GetArrayFromImage(image)
    array[array > high] = high
    array[array < low] = low
    array = (array - array.min()) / (array.max() - array.min()) * 255.0
    windowed = _with_geometry(image, sitk.GetImageFromArray(array))
    factor = (512 - 2 * SABS_BORDER) / 256
    b = SABS_BORDER
    cut = _with_geometry(windowed, sitk.GetImageFromArray(sitk.GetArrayFromImage(windowed)[:, b:-b, b:-b]))
    spacing = windowed.GetSpacing()
    out_image = resample(cut, [spacing[0] * factor, spacing[1] * factor, spacing[-1]], sitk.sitkLinear)
    cut_label = _with_geometry(label, sitk.GetImageFromArray(sitk.GetArrayFromImage(label)[:, b:-b, b:-b]))
    lspacing = label.GetSpacing()
    out_label = resample_labels_linear(cut_label, [lspacing[0] * factor, lspacing[1] * factor, lspacing[-1]],
                                       reference=out_image)
    return out_image, out_label


# ---------------------------------------------------------------------------------------------------------------------
# Writers

def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write(image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _sitk().WriteImage(image, str(path), True)


def _finish(folder: Path, spec: DatasetSpec, labels: Mapping[str, np.ndarray]) -> dict:
    classmap = build_classmap(labels, spec)
    (folder / "classmap_1.json").write_text(json.dumps(classmap))
    files = {p.name: dict(bytes=p.stat().st_size, sha256=_file_sha256(p))
             for p in sorted(folder.iterdir()) if p.is_file() and p.name != MANIFEST}
    manifest = dict(dataset=spec.name, scans=sorted(labels, key=int), files=files)
    (folder / MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def prepare_chaos(zip_path: str | Path, out: str | Path, *, scans: Iterable[str] | None = None) -> dict:
    """CHAOST2 from ``CHAOS_Train_Sets.zip`` into ``out/CHAOST2/chaos_MR_T2_normalized``; returns the manifest."""
    sitk = _sitk()
    folder = Path(out) / CHAOST2.folder
    folder.mkdir(parents=True, exist_ok=True)
    wanted = None if scans is None else {str(s) for s in scans}
    labels = {}
    with zipfile.ZipFile(zip_path) as archive:
        for pid, members in chaos_members(archive.namelist()).items():
            if wanted is not None and pid not in wanted:
                continue
            image, label = prepare_chaos_scan(read_chaos_scan(archive, pid, members))
            _write(image, folder / f"image_{pid}.nii.gz")
            _write(label, folder / f"label_{pid}.nii.gz")
            labels[pid] = sitk.GetArrayFromImage(label)
    return _finish(folder, CHAOST2, labels)


def prepare_sabs(zip_path: str | Path, out: str | Path) -> dict:
    """SABS from the BTCV ``RawData.zip`` into ``out/SABS/sabs_CT_normalized``; returns the manifest (with each new
    id's original BTCV id)."""
    import tempfile

    sitk = _sitk()
    folder = Path(out) / SABS.folder
    folder.mkdir(parents=True, exist_ok=True)
    labels, original = {}, {}
    with zipfile.ZipFile(zip_path) as archive:
        names = [n for n in archive.namelist() if "__MACOSX" not in n]
        images = sorted(n for n in names if _BTCV_IMAGE.search(n))
        label_of = {_BTCV_LABEL.search(n).group(1): n for n in names if _BTCV_LABEL.search(n)}
        if len(images) != SABS.scans:
            raise ValueError(f"expected {SABS.scans} labelled training scans, found {len(images)}")
        for index, member in enumerate(images):
            source = _BTCV_IMAGE.search(member).group(1)
            with tempfile.TemporaryDirectory() as tmp:
                volumes = []
                for name in (member, label_of[source]):
                    local = Path(tmp) / Path(name).name
                    local.write_bytes(archive.read(name))
                    volumes.append(sitk.ReadImage(str(local)))
            image, label = prepare_sabs_scan(*volumes)
            _write(image, folder / f"image_{index}.nii.gz")
            _write(label, folder / f"label_{index}.nii.gz")
            labels[str(index)] = sitk.GetArrayFromImage(label)
            original[str(index)] = source
    manifest = _finish(folder, SABS, labels)
    manifest["original_ids"] = original
    (folder / MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def _extract(archive_path: Path, into: Path, depth: int = 3) -> None:
    """Unpack a zip or tar archive and the archives inside it (regular files only, no absolute or parent paths)."""
    into.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(archive_path):
        with zipfile.ZipFile(archive_path) as archive:
            for info in archive.infolist():
                target = (into / info.filename).resolve()
                if info.is_dir() or not str(target).startswith(str(into.resolve())):
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(info) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
    elif tarfile.is_tarfile(archive_path):
        with tarfile.open(archive_path) as archive:
            for member in archive.getmembers():
                target = (into / member.name).resolve()
                if not member.isfile() or not str(target).startswith(str(into.resolve())):
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
    else:
        raise ValueError(f"{archive_path} is not a zip or tar archive")
    if depth > 1:
        for path in list(into.rglob("*")):
            if path.is_file() and not path.name.endswith((".nii.gz", ".nii")) and (
                    zipfile.is_zipfile(path) or tarfile.is_tarfile(path)):
                _extract(path, path.with_name(path.name + "_unpacked"), depth - 1)


def prepare_cmr(source: str | Path, out: str | Path, *, work: str | Path | None = None) -> dict:
    """CMR into ``out/CMR/cmr_MR_normalized`` from the ADNet line's preprocessed volumes (a folder or an archive
    holding ``image_<id>.nii.gz`` and ``label_<id>.nii.gz`` in one folder): images copied, labels remapped."""
    import tempfile

    sitk = _sitk()
    source = Path(source)
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        if source.is_file():
            _extract(source, Path(tmp))
            source = Path(tmp)
        files = [p for p in source.rglob("*.nii.gz") if "__MACOSX" not in p.parts and not p.name.startswith("._")]
        images = {_CMR_IMAGE.search(p.as_posix()).group(1): p for p in files if _CMR_IMAGE.search(p.as_posix())}
        found = {_CMR_LABEL.search(p.as_posix()).group(1): p for p in files if _CMR_LABEL.search(p.as_posix())}
        if sorted(images, key=int) != sorted(found, key=int) or len(images) != CMR.scans:
            raise ValueError(f"expected {CMR.scans} image / label pairs, found {len(images)} / {len(found)}")
        folder = Path(out) / CMR.folder
        folder.mkdir(parents=True, exist_ok=True)
        labels = {}
        for scan in sorted(images, key=int):
            shutil.copyfile(images[scan], folder / f"image_{scan}.nii.gz")
            label = sitk.ReadImage(str(found[scan]))
            values = sitk.GetArrayFromImage(label)
            present = {int(v) for v in np.unique(values)}
            if present <= {0, 1, 2, 3}:
                mapped = values.astype(np.uint8)
            elif present <= {0, *CMR_LABELS}:
                mapped = np.zeros(values.shape, dtype=np.uint8)
                for value, class_id in CMR_LABELS.items():
                    mapped[values == value] = class_id
            else:
                raise ValueError(f"CMR scan {scan}: unexpected label values {sorted(present)}")
            written = sitk.GetImageFromArray(mapped)
            written.CopyInformation(label)
            _write(written, folder / f"label_{scan}.nii.gz")
            labels[scan] = mapped
    return _finish(folder, CMR, labels)
