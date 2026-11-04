from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    brier_score_loss, confusion_matrix, f1_score, precision_score, roc_auc_score,
)


def expected_calibration_error(labels, probabilities, bins: int = 10) -> float:
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        selected = (probabilities >= low) & (probabilities < high if high < 1 else probabilities <= high)
        if selected.any():
            ece += selected.mean() * abs(labels[selected].mean() - probabilities[selected].mean())
    return float(ece)


def compute_metrics(labels, probabilities, loss: float, threshold: float) -> dict:
    labels = np.asarray(labels, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    precision = precision_score(labels, predictions, zero_division=0)
    npv = tn / (tn + fn) if tn + fn else 0.0
    auc = float(roc_auc_score(labels, probabilities)) if len(np.unique(labels)) == 2 else None
    pr_auc = float(average_precision_score(labels, probabilities)) if len(np.unique(labels)) == 2 else None
    return {
        "loss": float(loss), "threshold": float(threshold),
        "roc_auc": auc, "pr_auc": pr_auc,
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float((sensitivity + specificity) / 2.0),
        "sensitivity": float(sensitivity), "recall": float(sensitivity),
        "specificity": float(specificity), "precision_ppv": float(precision),
        "npv": float(npv), "f1_positive": float(f1_score(labels, predictions, zero_division=0)),
        "brier_score": float(brier_score_loss(labels, probabilities)),
        "ece_10_bins": expected_calibration_error(labels, probabilities),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def find_youden_threshold(labels, probabilities, config: dict) -> tuple[float, list[dict]]:
    train = config["training"]
    rows = []
    for threshold in np.linspace(train["threshold_search_min"], train["threshold_search_max"], train["threshold_search_steps"]):
        metric = compute_metrics(labels, probabilities, 0.0, float(threshold))
        metric["youden_index"] = metric["sensitivity"] + metric["specificity"] - 1
        rows.append(metric)
    valid = [row for row in rows if row["specificity"] >= train["min_threshold_specificity"]]
    candidates = valid or rows
    best = max(candidates, key=lambda row: (row["youden_index"], row["balanced_accuracy"], -abs(row["threshold"] - 0.5)))
    return float(best["threshold"]), rows
