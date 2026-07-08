"""Threshold optimization for fraud detection."""

from typing import Any, Dict, Optional, Tuple

import numpy as np
from sklearn.metrics import f1_score, precision_recall_curve, precision_score, recall_score


def optimize_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    method: str = "f1_score",
    fp_cost: float = 10.0,
    fn_cost: float = 100.0,
    transaction_amounts: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Find optimal classification threshold.

    Methods: f1_score, youden, precision_recall, cost_based
    """
    thresholds = np.arange(0.05, 0.95, 0.01)

    if method == "f1_score":
        return _optimize_f1(y_true, y_prob, thresholds)
    elif method == "youden":
        return _optimize_youden(y_true, y_prob, thresholds)
    elif method == "precision_recall":
        return _optimize_pr(y_true, y_prob)
    elif method == "cost_based":
        return _optimize_cost(y_true, y_prob, thresholds, transaction_amounts, fp_cost, fn_cost)
    else:
        raise ValueError(f"Unknown method: {method}")


def _optimize_f1(y_true, y_prob, thresholds) -> Dict[str, Any]:
    best_f1 = 0.0
    best_t = 0.5

    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t = t

    y_opt = (y_prob >= best_t).astype(int)
    return {
        "method": "f1_score",
        "optimal_threshold": float(best_t),
        "f1_score": float(best_f1),
        "precision": float(precision_score(y_true, y_opt, zero_division=0)),
        "recall": float(recall_score(y_true, y_opt, zero_division=0)),
    }


def _optimize_youden(y_true, y_prob, thresholds) -> Dict[str, Any]:
    best_j = -1.0
    best_t = 0.5

    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        tp = np.sum((y_true == 1) & (y_pred == 1))
        tn = np.sum((y_true == 0) & (y_pred == 0))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))

        sens = tp / (tp + fn) if (tp + fn) > 0 else 0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0
        j = sens + spec - 1

        if j > best_j:
            best_j = j
            best_t = t

    return {"method": "youden", "optimal_threshold": float(best_t), "youden_j": float(best_j)}


def _optimize_pr(y_true, y_prob) -> Dict[str, Any]:
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    f1s = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
    best_idx = np.argmax(f1s)

    return {
        "method": "precision_recall",
        "optimal_threshold": float(thresholds[best_idx]) if best_idx < len(thresholds) else 0.5,
        "precision": float(precisions[best_idx]),
        "recall": float(recalls[best_idx]),
        "f1_score": float(f1s[best_idx]),
    }


def _optimize_cost(y_true, y_prob, thresholds, amounts, fp_cost, fn_cost) -> Dict[str, Any]:
    best_cost = float("inf")
    best_t = 0.5

    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        fp = int(np.sum((y_true == 0) & (y_pred == 1)))
        fn = int(np.sum((y_true == 1) & (y_pred == 0)))

        if amounts is not None:
            fn_actual = float(np.asarray(amounts)[(y_true == 1) & (y_pred == 0)].sum())
            cost = (fp * fp_cost) + fn_actual
        else:
            cost = (fp * fp_cost) + (fn * fn_cost)

        if cost < best_cost:
            best_cost = cost
            best_t = t

    return {"method": "cost_based", "optimal_threshold": float(best_t), "total_cost": float(best_cost)}


def find_optimal_threshold(
    y_true: np.ndarray, y_prob: np.ndarray
) -> Tuple[float, Dict[str, Dict]]:
    """Find optimal threshold using multiple methods."""
    results = {}
    for method in ["f1_score", "youden", "precision_recall"]:
        results[method] = optimize_threshold(y_true, y_prob, method=method)

    best = results["f1_score"]
    return best["optimal_threshold"], results


if __name__ == "__main__":
    print("🧪 Testing Threshold Optimization\n")
    np.random.seed(42)
    y_true = np.array([0]*90 + [1]*10)
    y_prob = np.random.rand(100)
    y_prob[90:] += 0.3
    y_prob = np.clip(y_prob, 0, 1)

    threshold, results = find_optimal_threshold(y_true, y_prob)
    print(f"   Optimal threshold: {threshold:.4f}")
    for method, res in results.items():
        print(f"   {method}: {res}")
