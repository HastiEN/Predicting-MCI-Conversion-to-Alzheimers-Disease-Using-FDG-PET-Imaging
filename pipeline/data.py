from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import Dataset
from tqdm.auto import tqdm

from .utils import save_json, stable_hash


def load_manifest(config: dict) -> pd.DataFrame:
    path = Path(config["paths"]["manifest_csv"])
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")
    df = pd.read_csv(path)
    required = {"subject_id", "label", "nifti_path", "radiopharmaceutical", "status"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Manifest is missing columns: {sorted(missing)}")
    tracer = config["data"]["required_tracer"]
    df = df[
        (df["radiopharmaceutical"].astype(str) == tracer)
        & (df["status"].astype(str).str.upper() == "SUCCESS")
    ].copy()
    df["PTID"] = df["subject_id"].astype(str)
    df["Label"] = df["label"].astype(int)
    if df["PTID"].duplicated().any():
        dupes = df.loc[df["PTID"].duplicated(False), "PTID"].tolist()
        raise ValueError(f"Duplicate subjects in manifest: {dupes[:10]}")
    if set(df["Label"].unique()) != {0, 1}:
        raise ValueError(f"Expected binary labels 0/1, got {sorted(df['Label'].unique())}")
    expected = int(config["data"]["expected_subjects"])
    if len(df) != expected:
        raise ValueError(f"Expected {expected} FDG subjects, found {len(df)}")
    raw_dir = Path(config["paths"]["raw_nifti_dir"])
    paths = []
    for _, row in df.iterrows():
        source = Path(str(row["nifti_path"]))
        if not source.exists():
            source = raw_dir / source.name
        paths.append(str(source))
    df["source_path"] = paths
    return df.reset_index(drop=True)


def load_nifti_dhw(path: str | Path, target_shape: tuple[int, int, int]) -> tuple[np.ndarray, dict]:
    path = Path(path)
    image = nib.load(str(path), mmap=True)
    orientation = "".join(nib.aff2axcodes(image.affine))
    canonical = nib.as_closest_canonical(image)
    data = np.asarray(canonical.dataobj, dtype=np.float32)
    if data.ndim == 4:
        data = np.squeeze(data)
    if data.ndim != 3:
        raise ValueError(f"Expected a 3D volume, got {data.shape}: {path}")
    nan_count = int(np.isnan(data).sum())
    inf_count = int(np.isinf(data).sum())
    if nan_count or inf_count:
        raise ValueError(f"NaN/Inf found (nan={nan_count}, inf={inf_count}): {path}")
    original_shape = tuple(int(v) for v in data.shape)
    volume = np.transpose(data, (2, 1, 0)).astype(np.float32, copy=False)
    transposed_shape = tuple(int(v) for v in volume.shape)
    if transposed_shape != target_shape:
        tensor = torch.from_numpy(np.ascontiguousarray(volume))[None, None]
        volume = F.interpolate(
            tensor, size=target_shape, mode="trilinear", align_corners=False
        )[0, 0].numpy()
    volume = np.ascontiguousarray(volume, dtype=np.float32)
    audit = {
        "source_path": str(path),
        "orientation_before_canonical": orientation,
        "orientation_after_canonical": "RAS",
        "original_shape_xyz": original_shape,
        "transposed_shape_dhw": transposed_shape,
        "final_shape_dhw": list(volume.shape),
        "min": float(volume.min()),
        "max": float(volume.max()),
        "mean": float(volume.mean()),
        "std": float(volume.std()),
        "nan_count": nan_count,
        "inf_count": inf_count,
    }
    return volume, audit


def audit_sources(df: pd.DataFrame, config: dict, output_dir: Path) -> dict:
    rows = []
    target = tuple(config["data"]["whole_shape_dhw"])
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Audit PET", dynamic_ncols=True):
        record = {"PTID": row["PTID"], "Label": int(row["Label"]), "source_path": row["source_path"]}
        try:
            path = Path(row["source_path"])
            if not path.exists():
                raise FileNotFoundError(path)
            _, audit = load_nifti_dhw(path, target)
            record.update(audit)
            record.update({"status": "PASS", "error": ""})
        except Exception as exc:
            record.update({"status": "FAIL", "error": repr(exc)})
        rows.append(record)
    report = pd.DataFrame(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    report.to_csv(output_dir / "data_audit.csv", index=False)
    failed = report[report["status"] == "FAIL"]
    failed.to_csv(output_dir / "failed_subjects.csv", index=False)
    summary = {
        "subjects": int(len(report)),
        "passed": int((report["status"] == "PASS").sum()),
        "failed": int(len(failed)),
        "label_counts": {str(k): int(v) for k, v in df["Label"].value_counts().sort_index().items()},
    }
    save_json(output_dir / "data_audit_summary.json", summary)
    return summary


def _load_cam(path: str | Path, target_shape: tuple[int, int, int]) -> np.ndarray:
    cam = np.load(path, mmap_mode="r")
    cam = np.asarray(cam, dtype=np.float32)
    cam = np.squeeze(cam)
    if cam.ndim != 3:
        raise ValueError(f"Grad-CAM must be 3D, got {cam.shape}: {path}")
    if tuple(cam.shape) != target_shape:
        tensor = torch.from_numpy(np.ascontiguousarray(cam))[None, None]
        cam = F.interpolate(tensor, size=target_shape, mode="trilinear", align_corners=False)[0, 0].numpy()
    if not np.isfinite(cam).all():
        raise ValueError(f"Non-finite Grad-CAM: {path}")
    return np.maximum(cam, 0).astype(np.float32, copy=False)


def _bbox(mask: np.ndarray, margin: list[int]) -> list[int]:
    coords = np.argwhere(mask)
    if not len(coords):
        raise ValueError("Common ROI mask is empty")
    low = coords.min(axis=0)
    high = coords.max(axis=0) + 1
    low = np.maximum(low - np.asarray(margin), 0)
    high = np.minimum(high + np.asarray(margin), np.asarray(mask.shape))
    return [int(low[0]), int(high[0]), int(low[1]), int(high[1]), int(low[2]), int(high[2])]


def build_common_roi(config: dict, output_dir: Path) -> tuple[np.ndarray, list[int], dict]:
    mapping_path = Path(config["paths"]["gradcam_mapping_csv"])
    mapping = pd.read_csv(mapping_path)
    required = {"PTID", "gradcam_target1_path"}
    if not required.issubset(mapping.columns):
        raise ValueError(f"Grad-CAM mapping lacks {sorted(required - set(mapping.columns))}")
    if len(mapping) != config["data"]["expected_subjects"] or mapping["PTID"].nunique() != len(mapping):
        raise ValueError("Grad-CAM mapping must contain exactly one row per subject")
    shape = tuple(config["data"]["whole_shape_dhw"])
    mean_map = np.zeros(shape, dtype=np.float64)
    for row in tqdm(mapping.itertuples(index=False), total=len(mapping), desc="Mean Grad-CAM", dynamic_ncols=True):
        mean_map += _load_cam(row.gradcam_target1_path, shape)
    mean_map = (mean_map / len(mapping)).astype(np.float32)
    if mean_map.max() > 0:
        mean_map /= mean_map.max()
    positive = mean_map[mean_map > 0]
    threshold = float(np.percentile(positive, config["data"]["roi_percentile"]))
    mask = mean_map >= threshold
    structure = ndi.generate_binary_structure(3, 1)
    mask = ndi.binary_opening(mask, structure, iterations=config["data"]["roi_opening_iterations"])
    mask = ndi.binary_closing(mask, structure, iterations=config["data"]["roi_closing_iterations"])
    labels, count = ndi.label(mask)
    sizes = ndi.sum(mask, labels, index=np.arange(1, count + 1)) if count else []
    kept = np.zeros_like(mask, dtype=bool)
    components = []
    for index in np.argsort(sizes)[::-1][: config["data"]["roi_max_components"]]:
        size = int(sizes[index])
        if size >= config["data"]["roi_min_component_voxels"]:
            kept |= labels == int(index + 1)
            components.append(size)
    mask = ndi.binary_dilation(
        kept, structure, iterations=config["data"]["roi_dilation_iterations"]
    )
    bbox = _bbox(mask, config["data"]["roi_bbox_margin_dhw"])
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "common_mean_gradcam.npy", mean_map)
    np.save(output_dir / "common_roi_mask.npy", mask.astype(np.uint8))
    audit = {
        "scope": config["data"]["roi_template_scope"],
        "source_subjects": int(len(mapping)),
        "percentile": float(config["data"]["roi_percentile"]),
        "threshold": threshold,
        "mask_voxels": int(mask.sum()),
        "mask_fraction": float(mask.mean()),
        "bbox_dhw": bbox,
        "component_sizes": components,
        "warning": "All subjects contributed to this ROI; results are transductive/exploratory.",
    }
    save_json(output_dir / "common_roi_audit.json", audit)
    return mask, bbox, audit


def prepare_cache(df: pd.DataFrame, config: dict, rebuild: bool = False) -> pd.DataFrame:
    mode = config["data_mode"]
    store_arrays = bool(config["data"]["cache_preprocessed_arrays"])
    cache_dir = Path(config["paths"]["cache_root"]) / mode
    folder_name = "whole" if mode == "whole" else "common_mean_roi"
    array_dir = Path(config["paths"]["preprocessed_root"]) / folder_name
    cache_dir.mkdir(parents=True, exist_ok=True)
    array_dir.mkdir(parents=True, exist_ok=True)
    sources = []
    for row in df.itertuples(index=False):
        path = Path(row.source_path)
        stat = path.stat() if path.exists() else None
        sources.append({
            "PTID": row.PTID,
            "path": str(path),
            "bytes": stat.st_size if stat else None,
            "modified_ns": stat.st_mtime_ns if stat else None,
        })
    signature_input = {"mode": mode, "data": config["data"], "sources": sources}
    if mode == "roi":
        mapping_path = Path(config["paths"]["gradcam_mapping_csv"])
        mapping_stat = mapping_path.stat() if mapping_path.exists() else None
        signature_input["gradcam_mapping"] = {
            "path": str(mapping_path),
            "bytes": mapping_stat.st_size if mapping_stat else None,
            "modified_ns": mapping_stat.st_mtime_ns if mapping_stat else None,
        }
    signature = stable_hash(signature_input)
    index_path = cache_dir / "cache_index.csv"
    meta_path = cache_dir / "cache_meta.json"
    if not rebuild and index_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        index = pd.read_csv(index_path)
        if store_arrays and "PTID" in index.columns:
            index["cache_path"] = [str(array_dir / f"{ptid}.npy") for ptid in index["PTID"]]
        expected_pairs = set(zip(df["PTID"].astype(str), df["Label"].astype(int)))
        cached_pairs = (
            set(zip(index["PTID"].astype(str), index["Label"].astype(int)))
            if {"PTID", "Label"}.issubset(index.columns)
            else set()
        )
        valid = (
            len(index) == len(df)
            and expected_pairs == cached_pairs
        )
        if valid:
            try:
                if store_arrays:
                    expected_shape = tuple(
                        config["data"]["whole_shape_dhw"] if mode == "whole"
                        else config["data"]["roi_shape_dhw"]
                    )
                    for path in index["cache_path"]:
                        array = np.load(path, mmap_mode="r")
                        if tuple(array.shape) != expected_shape or array.dtype != np.float32:
                            valid = False
                            break
                else:
                    valid = all(Path(path).exists() for path in index["source_path"])
            except (OSError, ValueError, EOFError):
                valid = False
        if valid:
            index.to_csv(index_path, index=False)
            return index
    mask = bbox = None
    roi_audit = None
    if mode == "roi":
        mask, bbox, roi_audit = build_common_roi(config, array_dir / "roi_template")
    target = tuple(config["data"]["whole_shape_dhw"])
    roi_target = tuple(config["data"]["roi_shape_dhw"])
    rows = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Build {mode} cache", dynamic_ncols=True):
        volume, audit = load_nifti_dhw(row["source_path"], target)
        if mode == "roi":
            if config["data"]["apply_roi_mask_before_crop"]:
                volume = volume * mask.astype(np.float32)
            d0, d1, h0, h1, w0, w1 = bbox
            volume = volume[d0:d1, h0:h1, w0:w1]
            tensor = torch.from_numpy(np.ascontiguousarray(volume))[None, None]
            volume = F.interpolate(tensor, size=roi_target, mode="trilinear", align_corners=False)[0, 0].numpy()
        cache_path = array_dir / f"{row['PTID']}.npy"
        if store_arrays:
            np.save(cache_path, np.asarray(volume, dtype=np.float32))
        rows.append({
            "PTID": row["PTID"], "Label": int(row["Label"]),
            "source_path": row["source_path"],
            "cache_path": str(cache_path) if store_arrays else "",
            "storage_mode": "preprocessed_npy" if store_arrays else "source_nifti",
            "shape_dhw": str(tuple(volume.shape)), "orientation": audit["orientation_before_canonical"],
        })
    index = pd.DataFrame(rows)
    index.to_csv(index_path, index=False)
    save_json(meta_path, {"signature": signature, "mode": mode, "subjects": len(index), "roi": roi_audit})
    return index


class PETDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, config: dict):
        self.frame = frame.reset_index(drop=True)
        self.config = config
        self.mode = config["data_mode"]
        self.whole_shape = tuple(config["data"]["whole_shape_dhw"])
        self.roi_shape = tuple(config["data"]["roi_shape_dhw"])
        self.roi_mask = None
        self.roi_bbox = None
        if self.mode == "roi":
            template = Path(config["paths"]["preprocessed_root"]) / "common_mean_roi" / "roi_template"
            self.roi_mask = np.load(template / "common_roi_mask.npy", mmap_mode="r").astype(bool)
            audit = json.loads((template / "common_roi_audit.json").read_text(encoding="utf-8"))
            self.roi_bbox = [int(value) for value in audit["bbox_dhw"]]

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        if str(row.get("storage_mode", "preprocessed_npy")) == "preprocessed_npy":
            volume = np.asarray(np.load(row["cache_path"], mmap_mode="r"), dtype=np.float32)
        else:
            volume, _ = load_nifti_dhw(row["source_path"], self.whole_shape)
            if self.mode == "roi":
                if self.config["data"]["apply_roi_mask_before_crop"]:
                    volume = volume * self.roi_mask.astype(np.float32)
                d0, d1, h0, h1, w0, w1 = self.roi_bbox
                volume = volume[d0:d1, h0:h1, w0:w1]
                tensor = torch.from_numpy(np.ascontiguousarray(volume))[None, None]
                volume = F.interpolate(
                    tensor, size=self.roi_shape, mode="trilinear", align_corners=False
                )[0, 0].numpy()
        if volume.ndim != 3 or not np.isfinite(volume).all():
            raise ValueError(f"Invalid cached volume for {row['PTID']}: {volume.shape}")
        tensor = torch.from_numpy(np.array(volume, dtype=np.float32, copy=True)).unsqueeze(0)
        return tensor, torch.tensor(int(row["Label"]), dtype=torch.long), str(row["PTID"])


def make_folds(index: pd.DataFrame, config: dict):
    seed = int(config["seed"])
    splitter = StratifiedKFold(
        n_splits=config["split"]["num_folds"], shuffle=True, random_state=seed
    )
    folds = []
    for fold, (train_val_idx, test_idx) in enumerate(splitter.split(index, index["Label"]), 1):
        train_val = index.iloc[train_val_idx].reset_index(drop=True)
        test = index.iloc[test_idx].reset_index(drop=True)
        train, val = train_test_split(
            train_val,
            test_size=config["split"]["validation_fraction_of_outer_train"],
            random_state=seed,
            stratify=train_val["Label"],
        )
        folds.append((fold, train.reset_index(drop=True), val.reset_index(drop=True), test))
    return folds
