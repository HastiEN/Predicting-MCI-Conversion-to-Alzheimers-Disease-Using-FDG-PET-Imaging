from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ADNI_WORKSPACE = ROOT.parent if ROOT.name == "ADNI_final" else ROOT

BASE_CONFIG = {
    "project_name": "ADNI FDG-PET MCI-to-AD prediction",
    "seed": 42,
    "deterministic": True,
    "data_mode": "whole",
    "use_attention": True,
    "paths": {
        "manifest_csv": str(ROOT / "data" / "metadata" / "dicom_to_nifti_manifest.csv"),
        "raw_nifti_dir": str(
            ADNI_WORKSPACE / "1. new try" / "final_cohort_mci_sc_bl_fdg" / "nifti_fdg"
        ),
        "gradcam_mapping_csv": str(ROOT / "data" / "metadata" / "clean_615_gradcam_input_mapping.csv"),
        "preprocessed_root": str(ROOT / "data" / "preprocessed"),
        "cache_root": str(ROOT / "data" / "cache"),
        "output_root": str(ROOT / "outputs"),
    },
    "data": {
        "expected_subjects": 615,
        "required_tracer": "18F-FDG",
        "whole_shape_dhw": [96, 160, 160],
        "roi_shape_dhw": [48, 96, 96],
        "roi_percentile": 90.0,
        "roi_min_component_voxels": 150,
        "roi_max_components": 3,
        "roi_opening_iterations": 1,
        "roi_closing_iterations": 1,
        "roi_dilation_iterations": 2,
        "roi_bbox_margin_dhw": [4, 10, 10],
        "apply_roi_mask_before_crop": True,
        "roi_template_scope": "all_subjects_transductive_exploratory",
        "cache_preprocessed_arrays": True,
    },
    "split": {
        "num_folds": 5,
        "validation_fraction_of_outer_train": 0.20,
        "strategy": "v8_stratified_outer_kfold_with_inner_validation",
    },
    "training": {
        "batch_size": 2,
        "epochs": 85,
        "learning_rate": 1e-4,
        "weight_decay": 3e-4,
        "patience": 18,
        "min_epoch_for_best": 12,
        "early_stopping_start_epoch": 20,
        "grad_clip_norm": 2.0,
        "num_workers": 0,
        "positive_class_weight_multiplier": 1.0,
        "scheduler_eta_min_fraction": 0.05,
        "threshold_search_min": 0.10,
        "threshold_search_max": 0.80,
        "threshold_search_steps": 141,
        "checkpoint_auc_weight": 0.70,
        "checkpoint_balanced_accuracy_weight": 0.30,
        "checkpoint_loss_penalty_alpha": 0.05,
        "checkpoint_sens_spec_gap_penalty_alpha": 0.10,
        "checkpoint_smoothing_window": 5,
        "checkpoint_min_delta": 1e-4,
        "min_threshold_specificity": 0.50,
        "save_epoch_checkpoints": True,
        "checkpoint_every_epochs": 1,
    },
    "model": {
        "attention_centers_whole": [16, 32, 48, 64, 80],
        "attention_centers_roi": [8, 16, 24, 32, 40],
        "attention_sigma_whole": 15.0,
        "attention_sigma_roi": 8.0,
        "attention_peak_factor": 1.5,
        "channels": [8, 16, 32, 48],
        "block_dropout": [0.04, 0.06, 0.10],
        "classifier_hidden": 32,
        "classifier_dropout": [0.20, 0.10],
        "output_classes": 2,
    },
}

PRESETS = {
    "whole_attention": {"data_mode": "whole", "use_attention": True},
    "whole_no_attention": {"data_mode": "whole", "use_attention": False},
    "roi_attention": {"data_mode": "roi", "use_attention": True},
    "roi_no_attention": {"data_mode": "roi", "use_attention": False},
}


def _merge(base: dict, updates: dict) -> dict:
    out = deepcopy(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(experiment: str | None = None, config_path: str | None = None) -> dict:
    config = deepcopy(BASE_CONFIG)
    if experiment:
        if experiment not in PRESETS:
            raise ValueError(f"Unknown experiment: {experiment}. Choose from {sorted(PRESETS)}")
        config = _merge(config, PRESETS[experiment])
    if config_path:
        with Path(config_path).open("r", encoding="utf-8") as handle:
            config = _merge(config, json.load(handle))
    return config


def save_config(path: Path, config: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)
