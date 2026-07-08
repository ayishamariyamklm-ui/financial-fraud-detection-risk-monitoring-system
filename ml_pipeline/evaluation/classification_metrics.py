"""Standard classification metrics for fraud detection."""

from typing import Any, Dict, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Compute comprehensive classification metrics.

    Args:
        y_true: True labels (0/1)
        y_pred: Predicted labels (0/1)
        y_prob: Predicted probabilities for class 1

    Returns:
        Dictionary containing all metrics
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "matthews_corrcoef": float(matthews_corrcoef(y_true, y_pred)),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
        "true_positives": int(tp),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "specificity": float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
        "sensitivity": float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0,
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0,
        "false_negative_rate": float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0,
    }

    if y_prob is not None:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        metrics["pr_auc"] = float(average_precision_score(y_true, y_prob))

    return metrics


def print_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Model",
) -> str:
    """Print and return formatted classification report."""
    report = classification_report(
        y_true,
        y_pred,
        target_names=["Not Fraud", "Fraud"],
        digits=4,
        output_dict=False,
    )
    assert isinstance(report, str)
    header = f"\n{'=' * 70}\nClassification Report: {model_name}\n{'=' * 70}"
    print(header)
    print(report)
    print("=" * 70)
    return report


def get_prediction_distribution(y_prob: np.ndarray) -> Dict[str, float]:
    """Analyze distribution of predicted probabilities."""
    return {
        "mean": float(np.mean(y_prob)),
        "median": float(np.median(y_prob)),
        "std": float(np.std(y_prob)),
        "min": float(np.min(y_prob)),
        "max": float(np.max(y_prob)),
        "q25": float(np.percentile(y_prob, 25)),
        "q75": float(np.percentile(y_prob, 75)),
        "q95": float(np.percentile(y_prob, 95)),
    }


if __name__ == "__main__":
    print("🧪 Testing Classification Metrics\n")
    y_true = np.array([0, 0, 0, 1, 1, 0, 1, 0, 1, 0])
    y_pred = np.array([0, 0, 1, 1, 0, 0, 1, 0, 1, 0])
    y_prob = np.array([0.1, 0.2, 0.6, 0.9, 0.3, 0.1, 0.8, 0.2, 0.85, 0.15])

    metrics = compute_classification_metrics(y_true, y_pred, y_prob)
    for k, v in metrics.items():
        print(f"   {k}: {v}")
