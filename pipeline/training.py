from __future__ import annotations

import json
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .data import PETDataset
from .metrics import compute_metrics, find_youden_threshold
from .model import PETCNN, parameter_counts
from .utils import (
    atomic_torch_save,
    capture_rng_state,
    log,
    restore_rng_state,
    save_json,
    set_seed,
    stable_hash,
)


def class_weights(frame: pd.DataFrame, config: dict, device) -> torch.Tensor:
    counts = frame["Label"].value_counts()
    total = len(frame)
    weights = torch.tensor([total / (2 * counts[0]), total / (2 * counts[1])], dtype=torch.float32)
    weights[1] *= config["training"]["positive_class_weight_multiplier"]
    return weights.to(device)


def run_epoch(model, loader, criterion, device, config, optimizer=None, desc="Epoch"):
    training = optimizer is not None
    model.train(training)
    labels_all, probs_all, ids_all = [], [], []
    total_loss = total = 0
    grad_norms = []
    iterator = tqdm(loader, desc=desc, leave=False, dynamic_ncols=True)
    for images, labels, ptids in iterator:
        images, labels = images.to(device), labels.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config["training"]["grad_clip_norm"])
                if torch.isfinite(norm):
                    optimizer.step()
                    grad_norms.append(float(norm.detach().cpu()))
        probabilities = torch.softmax(logits.detach(), 1)[:, 1]
        total_loss += float(loss.detach().cpu()) * len(labels)
        total += len(labels)
        labels_all.extend(labels.cpu().tolist())
        probs_all.extend(probabilities.cpu().tolist())
        ids_all.extend(ptids)
        running = compute_metrics(labels_all, probs_all, total_loss / total, 0.5)
        iterator.set_postfix(loss=f"{running['loss']:.3f}", auc="NA" if running["roc_auc"] is None else f"{running['roc_auc']:.3f}")
    metrics = compute_metrics(labels_all, probs_all, total_loss / max(total, 1), 0.5)
    metrics["gradient_norm_mean"] = float(np.mean(grad_norms)) if grad_norms else None
    metrics["gradient_norm_max"] = float(np.max(grad_norms)) if grad_norms else None
    return metrics, labels_all, probs_all, ids_all


def selection_score(metrics: dict, config: dict) -> float:
    t = config["training"]
    return float(
        t["checkpoint_auc_weight"] * (metrics["roc_auc"] or 0)
        + t["checkpoint_balanced_accuracy_weight"] * metrics["balanced_accuracy"]
        - t["checkpoint_loss_penalty_alpha"] * metrics["loss"]
        - t["checkpoint_sens_spec_gap_penalty_alpha"]
        * abs(metrics["sensitivity"] - metrics["specificity"])
    )


def flatten_metrics(prefix: str, metrics: dict) -> dict:
    flat = {}
    for key, value in metrics.items():
        if key == "confusion_matrix":
            tn, fp = value[0]
            fn, tp = value[1]
            flat.update(
                {
                    f"{prefix}_tn": tn,
                    f"{prefix}_fp": fp,
                    f"{prefix}_fn": fn,
                    f"{prefix}_tp": tp,
                }
            )
        elif not isinstance(value, (list, dict)):
            flat[f"{prefix}_{key}"] = value
    return flat


def history_frame(history: list[dict]) -> pd.DataFrame:
    rows = []
    for item in history:
        row = {
            "epoch": item["epoch"],
            "learning_rate": item["learning_rate"],
            "epoch_time_sec": item["epoch_time_sec"],
            "smoothed_validation_auc": item["smoothed_validation_auc"],
            "selection_score": item["selection_score"],
            "is_best": item["is_best"],
        }
        row.update(flatten_metrics("train", item["train"]))
        row.update(flatten_metrics("validation_tuned", item["validation_at_tuned_threshold"]))
        row.update(flatten_metrics("validation_0_5", item["validation_at_0_5"]))
        rows.append(row)
    return pd.DataFrame(rows)


def prediction_frame(ids, labels, probabilities, threshold: float, split: str) -> pd.DataFrame:
    probabilities = np.asarray(probabilities, dtype=float)
    labels = np.asarray(labels, dtype=int)
    selected = (probabilities >= threshold).astype(int)
    fixed = (probabilities >= 0.5).astype(int)
    return pd.DataFrame(
        {
            "split": split,
            "PTID": ids,
            "true_label": labels,
            "prob_class_1": probabilities,
            "selected_threshold": float(threshold),
            "predicted_label": selected,
            "pred_at_0_5": fixed,
            "correct": selected == labels,
        }
    )


def checkpoint_payload(
    model,
    optimizer,
    scheduler,
    epoch,
    best_score,
    best_result,
    no_improve,
    history,
    config,
    fold,
    split_signature,
):
    return {
        "checkpoint_version": 2,
        "fold": int(fold),
        "epoch": int(epoch),
        "next_epoch": int(epoch) + 1,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_score": float(best_score),
        "best_result": best_result,
        "no_improve": int(no_improve),
        "history": history,
        "config": config,
        "config_hash": stable_hash(config),
        "split_signature": split_signature,
        "rng_state": capture_rng_state(),
    }


def save_plots(history: list[dict], result: dict, fold_dir: Path) -> None:
    epochs = [row["epoch"] for row in history]
    curves = [
        ("loss", "Loss", "training_loss_curve.png"),
        ("accuracy", "Accuracy", "training_accuracy_curve.png"),
        ("roc_auc", "AUROC", "training_auc_curve.png"),
        ("f1_positive", "Positive-class F1", "training_f1_curve.png"),
    ]
    for key, title, name in curves:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(epochs, [row["train"].get(key) for row in history], label="Train")
        ax.plot(epochs, [row["validation_at_tuned_threshold"].get(key) for row in history], label="Validation")
        ax.set(xlabel="Epoch", ylabel=title, title=title)
        ax.legend()
        fig.tight_layout()
        fig.savefig(fold_dir / name, dpi=160)
        plt.close(fig)
    matrix = np.asarray(result["best"]["validation"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(matrix, cmap="Blues")
    ax.set(xticks=[0, 1], yticks=[0, 1], xlabel="Predicted", ylabel="True", title="Best validation confusion matrix")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, int(matrix[i, j]), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(fold_dir / "confusion_matrix_best_validation.png", dpi=160)
    plt.close(fig)


def train_fold(
    fold,
    train_df,
    val_df,
    test_df,
    fold_dir: Path,
    config: dict,
    device,
    resume: bool = False,
) -> dict:
    set_seed(config["seed"], config["deterministic"])
    final_path = fold_dir / "final_results.json"
    if resume and final_path.exists():
        log(f"Fold {fold}: completed result found; skipping training.", fold_dir / "run.log")
        return json.loads(final_path.read_text(encoding="utf-8"))
    if fold_dir.exists() and not resume:
        raise FileExistsError(f"Fold output already exists: {fold_dir}")
    fold_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = fold_dir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    save_json(fold_dir / "config.json", config)
    train_df.to_csv(fold_dir / "train.csv", index=False)
    val_df.to_csv(fold_dir / "validation.csv", index=False)
    test_df.to_csv(fold_dir / "test.csv", index=False)
    log_path = fold_dir / "run.log"
    split_signature = stable_hash(
        {
            "train": train_df[["PTID", "Label"]].to_dict("records"),
            "validation": val_df[["PTID", "Label"]].to_dict("records"),
            "test": test_df[["PTID", "Label"]].to_dict("records"),
        }
    )
    save_json(
        fold_dir / "fold_status.json",
        {"status": "running", "fold": fold, "split_signature": split_signature},
    )
    loader_args = dict(
        batch_size=config["training"]["batch_size"],
        num_workers=config["training"]["num_workers"],
        pin_memory=device.type == "cuda",
    )
    train_loader = DataLoader(PETDataset(train_df, config), shuffle=True, **loader_args)
    train_eval_loader = DataLoader(PETDataset(train_df, config), shuffle=False, **loader_args)
    val_loader = DataLoader(PETDataset(val_df, config), shuffle=False, **loader_args)
    test_loader = DataLoader(PETDataset(test_df, config), shuffle=False, **loader_args)
    model = PETCNN(config).to(device)
    counts = parameter_counts(model)
    weights = class_weights(train_df, config, device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config["training"]["epochs"],
        eta_min=config["training"]["learning_rate"]
        * config["training"]["scheduler_eta_min_fraction"],
    )
    log(f"Fold {fold}: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}", log_path)
    log(f"Class weights: {weights.detach().cpu().tolist()}", log_path)
    log(f"Parameters: {counts}", log_path)
    first = next(iter(train_eval_loader))[0].to(device)
    with torch.no_grad():
        first_logits = model(first)
    log(f"First batch: input={tuple(first.shape)}, logits={tuple(first_logits.shape)}", log_path)

    best_score, best_result, no_improve = -float("inf"), None, 0
    history = []
    start_epoch = 1
    last_checkpoint = fold_dir / "last_model.pt"
    if resume and last_checkpoint.exists():
        checkpoint = torch.load(last_checkpoint, map_location=device, weights_only=False)
        required = {"optimizer_state_dict", "scheduler_state_dict", "history", "rng_state"}
        missing = required - set(checkpoint)
        if missing:
            raise RuntimeError(
                f"Checkpoint predates resumable format and is missing {sorted(missing)}: {last_checkpoint}"
            )
        if checkpoint.get("config_hash") != stable_hash(config):
            raise RuntimeError("Resume stopped because the saved and current configs differ.")
        if checkpoint.get("split_signature") != split_signature:
            raise RuntimeError("Resume stopped because the fold subject split differs.")
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = int(checkpoint["next_epoch"])
        best_score = float(checkpoint["best_score"])
        best_result = checkpoint.get("best_result")
        no_improve = int(checkpoint["no_improve"])
        history = checkpoint["history"]
        restore_rng_state(checkpoint["rng_state"])
        log(f"Resuming fold {fold} at epoch {start_epoch} from {last_checkpoint.name}.", log_path)
    elif resume:
        log(f"Fold {fold}: no checkpoint found; starting from epoch 1.", log_path)

    stopping_already_reached = (
        start_epoch - 1 >= config["training"]["early_stopping_start_epoch"]
        and no_improve >= config["training"]["patience"]
    )
    if stopping_already_reached:
        log(
            "Saved checkpoint had already reached early stopping; proceeding to final evaluation.",
            log_path,
        )
    epoch_range = (
        range(0)
        if stopping_already_reached
        else range(start_epoch, config["training"]["epochs"] + 1)
    )
    for epoch in tqdm(epoch_range, desc=f"Fold {fold} epochs", dynamic_ncols=True):
        started = time.time()
        learning_rate = optimizer.param_groups[0]["lr"]
        train_metrics, _, _, _ = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            config,
            optimizer,
            f"Fold {fold} train {epoch}",
        )
        val_fixed, val_labels, val_probs, val_ids = run_epoch(
            model,
            val_loader,
            criterion,
            device,
            config,
            None,
            f"Fold {fold} valid {epoch}",
        )
        threshold, _ = find_youden_threshold(val_labels, val_probs, config)
        val_metrics = compute_metrics(val_labels, val_probs, val_fixed["loss"], threshold)
        window = max(1, int(config["training"]["checkpoint_smoothing_window"]))
        previous = history[-(window - 1) :] if window > 1 else []
        recent_auc = [
            item["validation_at_tuned_threshold"]["roc_auc"]
            for item in previous
            if item["validation_at_tuned_threshold"]["roc_auc"] is not None
        ]
        recent_auc.append(val_metrics["roc_auc"] or 0.0)
        smoothed_auc = float(np.mean(recent_auc))
        score_metrics = dict(val_metrics)
        score_metrics["roc_auc"] = smoothed_auc
        score = selection_score(score_metrics, config)
        eligible = epoch >= config["training"]["min_epoch_for_best"]
        is_best = eligible and score > best_score + config["training"]["checkpoint_min_delta"]
        if is_best:
            best_score, no_improve = score, 0
            best_result = {
                "epoch": epoch,
                "score": score,
                "threshold": threshold,
                "validation": val_metrics,
                "selection_reason": "highest combined validation score so far",
            }
            atomic_torch_save(
                {
                    "model_state_dict": deepcopy(model.state_dict()),
                    "config": config,
                    "config_hash": stable_hash(config),
                    "split_signature": split_signature,
                    "result": best_result,
                },
                fold_dir / "best_model.pt",
            )
            prediction_frame(
                val_ids, val_labels, val_probs, threshold, "validation"
            ).to_csv(fold_dir / "best_validation_predictions.csv", index=False)
        elif eligible:
            no_improve += 1
        row = {
            "epoch": epoch,
            "learning_rate": learning_rate,
            "epoch_time_sec": time.time() - started,
            "train": train_metrics,
            "validation_at_tuned_threshold": val_metrics,
            "validation_at_0_5": val_fixed,
            "smoothed_validation_auc": smoothed_auc,
            "selection_score": score,
            "is_best": is_best,
        }
        history.append(row)
        save_json(fold_dir / "metrics_per_epoch.json", history)
        history_frame(history).to_csv(fold_dir / "metrics_per_epoch.csv", index=False)
        log(
            f"Epoch {epoch:03d} train_auc={train_metrics['roc_auc']:.3f} "
            f"val_auc={val_metrics['roc_auc']:.3f} val_f1={val_metrics['f1_positive']:.3f} "
            f"score={score:.3f} best={is_best}",
            log_path,
        )
        scheduler.step()
        payload = checkpoint_payload(
            model,
            optimizer,
            scheduler,
            epoch,
            best_score,
            best_result,
            no_improve,
            history,
            config,
            fold,
            split_signature,
        )
        checkpoint_every = max(1, int(config["training"]["checkpoint_every_epochs"]))
        if config["training"]["save_epoch_checkpoints"] and epoch % checkpoint_every == 0:
            atomic_torch_save(payload, checkpoint_dir / f"epoch_{epoch:03d}.pt")
        atomic_torch_save(payload, last_checkpoint)
        if (
            epoch >= config["training"]["early_stopping_start_epoch"]
            and no_improve >= config["training"]["patience"]
        ):
            log(
                f"Early stopping: no score improvement for {no_improve} eligible epochs.",
                log_path,
            )
            break

    if best_result is None:
        raise RuntimeError(f"Fold {fold} did not produce an eligible checkpoint")
    best_checkpoint = torch.load(
        fold_dir / "best_model.pt", map_location=device, weights_only=False
    )
    model.load_state_dict(best_checkpoint["model_state_dict"])
    threshold = float(best_result["threshold"])
    train_fixed, train_labels, train_probs, train_ids = run_epoch(
        model, train_eval_loader, criterion, device, config, None, f"Fold {fold} final train"
    )
    val_fixed, val_labels, val_probs, val_ids = run_epoch(
        model, val_loader, criterion, device, config, None, f"Fold {fold} final validation"
    )
    test_fixed, test_labels, test_probs, test_ids = run_epoch(
        model, test_loader, criterion, device, config, None, f"Fold {fold} test"
    )
    train_metrics = compute_metrics(train_labels, train_probs, train_fixed["loss"], threshold)
    val_metrics = compute_metrics(val_labels, val_probs, val_fixed["loss"], threshold)
    test_metrics = compute_metrics(test_labels, test_probs, test_fixed["loss"], threshold)
    _, threshold_rows = find_youden_threshold(val_labels, val_probs, config)
    pd.DataFrame(threshold_rows).to_csv(
        fold_dir / "threshold_search_validation.csv", index=False
    )
    prediction_frame(train_ids, train_labels, train_probs, threshold, "train").to_csv(
        fold_dir / "train_predictions.csv", index=False
    )
    prediction_frame(val_ids, val_labels, val_probs, threshold, "validation").to_csv(
        fold_dir / "validation_predictions.csv", index=False
    )
    prediction_frame(test_ids, test_labels, test_probs, threshold, "test").to_csv(
        fold_dir / "test_predictions.csv", index=False
    )
    split_metric_rows = []
    for split_name, metrics in (
        ("train", train_metrics),
        ("validation", val_metrics),
        ("test", test_metrics),
    ):
        metric_row = {
            "fold": fold,
            "split": split_name,
            "best_epoch": best_result["epoch"],
            "selected_threshold": threshold,
        }
        metric_row.update(
            {key.removeprefix("metric_"): value for key, value in flatten_metrics("metric", metrics).items()}
        )
        split_metric_rows.append(metric_row)
    pd.DataFrame(split_metric_rows).to_csv(fold_dir / "split_metrics.csv", index=False)
    best_result["validation"] = val_metrics
    result = {
        "fold": fold,
        "parameter_counts": counts,
        "class_weights": weights.detach().cpu().tolist(),
        "best": best_result,
        "train": train_metrics,
        "validation": val_metrics,
        "test": test_metrics,
        "resumed": bool(resume and start_epoch > 1),
    }
    save_json(final_path, result)
    final_row = {
        "fold": fold,
        "best_epoch": best_result["epoch"],
        "selection_score": best_result["score"],
        "selected_threshold": threshold,
    }
    final_row.update(flatten_metrics("train", train_metrics))
    final_row.update(flatten_metrics("validation", val_metrics))
    final_row.update(flatten_metrics("test", test_metrics))
    pd.DataFrame([final_row]).to_csv(fold_dir / "final_results.csv", index=False)
    save_plots(history, result, fold_dir)
    save_json(
        fold_dir / "fold_status.json",
        {
            "status": "complete",
            "fold": fold,
            "last_epoch": history[-1]["epoch"],
            "best_epoch": best_result["epoch"],
            "split_signature": split_signature,
        },
    )
    return result
