"""Evaluation metrics, confusion matrix reconciliation, and curve extraction."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

METRIC_KEYS: tuple[str, ...] = (
    "average_precision",
    "roc_auc",
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1",
    "mcc",
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
) -> dict[str, Any]:
    """Compute binary classification and ranking metrics with explicit undefined handling."""
    n_samples = len(y_true)
    pos_count = int(np.sum(y_true == 1))
    neg_count = int(np.sum(y_true == 0))
    prevalence = float(pos_count / n_samples) if n_samples > 0 else 0.0

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    if tn + fp + fn + tp != n_samples:
        raise AssertionError(
            f"Confusion matrix total ({tn + fp + fn + tp}) != n_samples ({n_samples})"
        )

    has_both_classes = pos_count > 0 and neg_count > 0
    ap_val: float | None = (
        float(average_precision_score(y_true, y_score)) if pos_count > 0 else None
    )
    roc_val: float | None = (
        float(roc_auc_score(y_true, y_score)) if has_both_classes else None
    )

    acc_val = float(accuracy_score(y_true, y_pred)) if n_samples > 0 else None
    bal_acc_val = (
        float(balanced_accuracy_score(y_true, y_pred)) if has_both_classes else None
    )
    prec_val = float(precision_score(y_true, y_pred, zero_division=0))
    rec_val = float(recall_score(y_true, y_pred, zero_division=0))
    f1_val = float(f1_score(y_true, y_pred, zero_division=0))
    mcc_val = (
        float(matthews_corrcoef(y_true, y_pred))
        if (tp + fp) > 0 and (tp + fn) > 0 and (tn + fp) > 0 and (tn + fn) > 0
        else 0.0
    )

    return {
        "n_samples": n_samples,
        "positive_count": pos_count,
        "negative_count": neg_count,
        "positive_prevalence": round(prevalence, 6),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "average_precision": round(ap_val, 6) if ap_val is not None else None,
        "roc_auc": round(roc_val, 6) if roc_val is not None else None,
        "accuracy": round(acc_val, 6) if acc_val is not None else None,
        "balanced_accuracy": round(bal_acc_val, 6) if bal_acc_val is not None else None,
        "precision": round(prec_val, 6),
        "recall": round(rec_val, 6),
        "f1": round(f1_val, 6),
        "mcc": round(mcc_val, 6),
    }


def summarize_fold_metrics(fold_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute fold-averaged mean and sample standard deviation across folds."""
    summary: dict[str, Any] = {
        "n_folds": len(fold_records),
        "total_val_samples": sum(int(r["n_samples"]) for r in fold_records),
        "total_positives": sum(int(r["positive_count"]) for r in fold_records),
        "total_tp": sum(int(r["tp"]) for r in fold_records),
        "total_fp": sum(int(r["fp"]) for r in fold_records),
        "total_tn": sum(int(r["tn"]) for r in fold_records),
        "total_fn": sum(int(r["fn"]) for r in fold_records),
        "mean_fit_time_s": round(float(np.mean([r["fit_time_s"] for r in fold_records])), 6),
        "mean_pred_time_s": round(float(np.mean([r["pred_time_s"] for r in fold_records])), 6),
        "total_fit_time_s": round(float(np.sum([r["fit_time_s"] for r in fold_records])), 6),
        "total_pred_time_s": round(float(np.sum([r["pred_time_s"] for r in fold_records])), 6),
    }
    for key in METRIC_KEYS:
        vals = [float(r[key]) for r in fold_records if r[key] is not None]
        if vals:
            summary[f"{key}_mean"] = round(float(np.mean(vals)), 6)
            summary[f"{key}_std"] = round(
                float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                6,
            )
        else:
            summary[f"{key}_mean"] = None
            summary[f"{key}_std"] = None
    return summary


def compute_curve_points(
    y_true: np.ndarray,
    y_score: np.ndarray,
) -> tuple[list[dict[str, float]], list[dict[str, float]]]:
    """Compute Precision-Recall and ROC curve points."""
    prec, rec, _ = precision_recall_curve(y_true, y_score)
    pr_points = [
        {"recall": round(float(r), 6), "precision": round(float(p), 6)}
        for p, r in zip(prec, rec, strict=True)
    ]
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_points = [
        {"fpr": round(float(f), 6), "tpr": round(float(t), 6)}
        for f, t in zip(fpr, tpr, strict=True)
    ]
    return pr_points, roc_points
