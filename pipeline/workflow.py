from __future__ import annotations

import importlib.metadata as package_metadata
import json
import platform
import shutil
import socket
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from .config import ROOT, save_config
from .cache_builder import prepare_cache
from .data_handler import audit_sources, load_manifest, make_folds
from .training import train_fold
from .utils import log, new_run_dir, save_json, set_seed, stable_hash


def audit(config: dict) -> dict:
    frame = load_manifest(config)
    output = Path(config["paths"]["output_root"]) / "audits" / config["data_mode"]
    return audit_sources(frame, config, output)


def prepare(config: dict, rebuild_cache: bool = False) -> pd.DataFrame:
    frame = load_manifest(config)
    return prepare_cache(frame, config, rebuild_cache)


def environment_snapshot(device) -> dict:
    packages = {}
    for package in (
        "numpy",
        "pandas",
        "torch",
        "scikit-learn",
        "scipy",
        "nibabel",
        "matplotlib",
        "tqdm",
    ):
        try:
            packages[package] = package_metadata.version(package)
        except package_metadata.PackageNotFoundError:
            packages[package] = None
    return {
        "captured_at": datetime.now().isoformat(timespec="seconds"),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "packages": packages,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "gpu_memory_bytes": (
            int(torch.cuda.get_device_properties(0).total_memory)
            if device.type == "cuda"
            else None
        ),
        "cuda_reported_by_pytorch": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "seed": None,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    }


def train(
    config: dict,
    rebuild_cache: bool = False,
    resume_run_dir: str | Path | None = None,
) -> Path:
    set_seed(config["seed"], config["deterministic"])
    index = prepare(config, rebuild_cache)
    name = f"{config['data_mode']}_{'attention' if config['use_attention'] else 'no_attention'}"
    resume = resume_run_dir is not None
    run_dir = Path(resume_run_dir).resolve() if resume else new_run_dir(Path(config["paths"]["output_root"]), name)
    if resume:
        if not run_dir.exists():
            raise FileNotFoundError(f"Resume run does not exist: {run_dir}")
        saved_config_path = run_dir / "config.json"
        if not saved_config_path.exists():
            raise FileNotFoundError(f"Resume config is missing: {saved_config_path}")
        saved_config = json.loads(saved_config_path.read_text(encoding="utf-8"))
        if stable_hash(saved_config) != stable_hash(config):
            raise RuntimeError("Resume config differs from the run's saved config.")
    else:
        save_config(run_dir / "config.json", config)
        source_dir = run_dir / "source"
        source_dir.mkdir()
        shutil.copy2(ROOT / "main.py", source_dir / "main.py")
        shutil.copytree(
            ROOT / "pipeline",
            source_dir / "pipeline",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        shutil.copytree(ROOT / "configs", source_dir / "configs")
    index.to_csv(run_dir / "subjects.csv", index=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    environment = environment_snapshot(device)
    environment["seed"] = config["seed"]
    if not (run_dir / "environment.json").exists():
        save_json(run_dir / "environment.json", environment)
    if resume:
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        save_json(run_dir / f"environment_resume_{stamp}.json", environment)
    log(f"Run: {run_dir}", run_dir / "run.log")
    log(f"Device: {environment['device']} | GPU: {environment['gpu']}", run_dir / "run.log")
    save_json(
        run_dir / "run_status.json",
        {
            "status": "running",
            "resumed": resume,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "config_hash": stable_hash(config),
        },
    )
    results = []
    folds = make_folds(index, config)
    split_rows = []
    for fold, train_df, val_df, test_df in folds:
        train_ids, val_ids, test_ids = set(train_df.PTID), set(val_df.PTID), set(test_df.PTID)
        for name, frame in (("train", train_df), ("validation", val_df), ("test", test_df)):
            counts = frame["Label"].value_counts()
            split_rows.append({
                "fold": fold,
                "split": name,
                "subjects": len(frame),
                "class_0": int(counts.get(0, 0)),
                "class_1": int(counts.get(1, 0)),
                "class_1_fraction": float(counts.get(1, 0) / len(frame)),
                "train_validation_overlap": len(train_ids & val_ids),
                "train_test_overlap": len(train_ids & test_ids),
                "validation_test_overlap": len(val_ids & test_ids),
            })
    pd.DataFrame(split_rows).to_csv(run_dir / "split_verification.csv", index=False)
    active_fold = None
    try:
        for fold, train_df, val_df, test_df in tqdm(folds, desc="K-fold", dynamic_ncols=True):
            active_fold = fold
            results.append(
                train_fold(
                    fold,
                    train_df,
                    val_df,
                    test_df,
                    run_dir / f"fold_{fold}",
                    config,
                    device,
                    resume=resume,
                )
            )
    except Exception as exc:
        save_json(
            run_dir / "run_status.json",
            {
                "status": "failed",
                "resumed": resume,
                "failed_fold": active_fold,
                "updated_at": datetime.now().isoformat(timespec="seconds"),
                "error": repr(exc),
                "traceback": traceback.format_exc(),
                "config_hash": stable_hash(config),
            },
        )
        raise
    test_auc = [row["test"]["roc_auc"] for row in results]
    val_auc = [row["best"]["validation"]["roc_auc"] for row in results]
    summary = {
        "folds": results,
        "mean_best_validation_auc": float(np.mean(val_auc)),
        "std_best_validation_auc": float(np.std(val_auc)),
        "mean_test_auc": float(np.mean(test_auc)),
        "std_test_auc": float(np.std(test_auc)),
        "run_dir": str(run_dir),
    }
    save_json(run_dir / "kfold_results.json", summary)
    fold_rows = []
    split_rows_all = []
    for result in results:
        fold_row = {
            "fold": result["fold"],
            "best_epoch": result["best"]["epoch"],
            "selection_score": result["best"]["score"],
            "selected_threshold": result["best"]["threshold"],
        }
        for split_name in ("train", "validation", "test"):
            metrics = result[split_name]
            for key, value in metrics.items():
                if key == "confusion_matrix":
                    tn, fp = value[0]
                    fn, tp = value[1]
                    fold_row.update(
                        {
                            f"{split_name}_tn": tn,
                            f"{split_name}_fp": fp,
                            f"{split_name}_fn": fn,
                            f"{split_name}_tp": tp,
                        }
                    )
                elif not isinstance(value, (list, dict)):
                    fold_row[f"{split_name}_{key}"] = value
            split_row = {
                "fold": result["fold"],
                "split": split_name,
                "best_epoch": result["best"]["epoch"],
                "selected_threshold": result["best"]["threshold"],
            }
            split_row.update(
                {
                    key: value
                    for key, value in metrics.items()
                    if not isinstance(value, (list, dict))
                }
            )
            tn, fp = metrics["confusion_matrix"][0]
            fn, tp = metrics["confusion_matrix"][1]
            split_row.update({"tn": tn, "fp": fp, "fn": fn, "tp": tp})
            split_rows_all.append(split_row)
        fold_rows.append(fold_row)
    pd.DataFrame(fold_rows).to_csv(run_dir / "fold_results.csv", index=False)
    split_frame = pd.DataFrame(split_rows_all)
    split_frame.to_csv(run_dir / "train_validation_test_results.csv", index=False)
    summary_rows = []
    for split_name in ("train", "validation", "test"):
        part = split_frame[split_frame["split"] == split_name]
        for metric in (
            "loss",
            "roc_auc",
            "pr_auc",
            "accuracy",
            "balanced_accuracy",
            "sensitivity",
            "specificity",
            "precision_ppv",
            "npv",
            "f1_positive",
            "brier_score",
            "ece_10_bins",
        ):
            summary_rows.append(
                {
                    "split": split_name,
                    "metric": metric,
                    "mean": float(part[metric].mean()),
                    "std": float(part[metric].std(ddof=0)),
                    "min": float(part[metric].min()),
                    "max": float(part[metric].max()),
                }
            )
    pd.DataFrame(summary_rows).to_csv(run_dir / "kfold_metrics_summary.csv", index=False)
    save_json(
        run_dir / "run_status.json",
        {
            "status": "complete",
            "resumed": resume,
            "completed_at": datetime.now().isoformat(timespec="seconds"),
            "folds_completed": len(results),
            "config_hash": stable_hash(config),
        },
    )
    return run_dir


def evaluate(run_dir: str | Path) -> dict:
    run_dir = Path(run_dir)
    path = run_dir / "kfold_results.json"
    if not path.exists():
        raise FileNotFoundError(f"Completed result not found: {path}")
    import json
    summary = json.loads(path.read_text(encoding="utf-8"))
    print(f"Mean validation AUC: {summary['mean_best_validation_auc']:.4f}")
    print(f"Mean test AUC: {summary['mean_test_auc']:.4f}")
    return summary
