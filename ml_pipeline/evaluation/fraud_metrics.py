"""Business-oriented fraud detection metrics."""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


def compute_fraud_business_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    transaction_amounts: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute fraud-specific business metrics."""
    total = len(y_true)
    actual_frauds = int(np.sum(y_true == 1))
    detected = int(np.sum((y_true == 1) & (y_pred == 1)))
    missed = int(np.sum((y_true == 1) & (y_pred == 0)))
    false_alarms = int(np.sum((y_true == 0) & (y_pred == 1)))

    metrics = {
        "total_transactions": total,
        "actual_frauds": actual_frauds,
        "detected_frauds": detected,
        "missed_frauds": missed,
        "false_alarms": false_alarms,
        "fraud_detection_rate": float(detected / actual_frauds) if actual_frauds > 0 else 0.0,
        "fraud_miss_rate": float(missed / actual_frauds) if actual_frauds > 0 else 0.0,
        "false_alarm_rate": float(false_alarms / (total - actual_frauds)) if (total - actual_frauds) > 0 else 0.0,
        "fraud_percentage": float(actual_frauds / total * 100),
    }

    if transaction_amounts is not None:
        amounts = np.asarray(transaction_amounts)
        fraud_mask = y_true == 1
        detected_mask = (y_true == 1) & (y_pred == 1)
        missed_mask = (y_true == 1) & (y_pred == 0)

        total_fraud_amount = float(amounts[fraud_mask].sum())
        saved = float(amounts[detected_mask].sum())
        lost = float(amounts[missed_mask].sum())

        metrics.update({
            "total_fraud_amount_usd": total_fraud_amount,
            "amount_saved_usd": saved,
            "amount_lost_usd": lost,
            "amount_recovery_rate": float(saved / total_fraud_amount) if total_fraud_amount > 0 else 0.0,
            "avg_fraud_transaction_amount": float(amounts[fraud_mask].mean()) if actual_frauds > 0 else 0.0,
        })

    return metrics


def compute_cost_analysis(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    false_positive_cost: float = 10.0,
    false_negative_cost: float = 100.0,
    transaction_amounts: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute cost-based analysis."""
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))

    fp_cost = fp * false_positive_cost

    if transaction_amounts is not None:
        amounts = np.asarray(transaction_amounts)
        fn_cost = float(amounts[(y_true == 1) & (y_pred == 0)].sum())
        savings = float(amounts[(y_true == 1) & (y_pred == 1)].sum())
    else:
        fn_cost = fn * false_negative_cost
        savings = tp * false_negative_cost

    total_cost = fp_cost + fn_cost
    net_benefit = savings - fp_cost

    return {
        "false_positive_count": fp,
        "false_negative_count": fn,
        "true_positive_count": tp,
        "false_positive_cost": float(fp_cost),
        "false_negative_cost": float(fn_cost),
        "total_cost": float(total_cost),
        "amount_saved": float(savings),
        "net_benefit": float(net_benefit),
        "cost_per_transaction": float(total_cost / len(y_true)) if len(y_true) > 0 else 0.0,
    }


def compute_alert_precision_at_k(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    k_values: Optional[List[int]] = None,
) -> Dict[str, float]:
    """Precision at top-K alerts."""
    if k_values is None:
        k_values = [10, 50, 100, 500, 1000]

    sorted_idx = np.argsort(y_prob)[::-1]
    sorted_true = y_true[sorted_idx]

    result = {}
    for k in k_values:
        if k <= len(y_true):
            top_k_frauds = int(np.sum(sorted_true[:k]))
            result[f"precision_at_{k}"] = float(top_k_frauds / k)

    return result


if __name__ == "__main__":
    print("🧪 Testing Fraud Metrics\n")
    y_true = np.array([0, 0, 0, 1, 1, 0, 1, 0])
    y_pred = np.array([0, 0, 1, 1, 0, 0, 1, 0])
    amounts = np.array([100, 200, 500, 5000, 3000, 150, 8000, 250])

    biz = compute_fraud_business_metrics(y_true, y_pred, amounts)
    for k, v in biz.items():
        print(f"   {k}: {v}")

    print("\n   Cost Analysis:")
    cost = compute_cost_analysis(y_true, y_pred, transaction_amounts=amounts)
    for k, v in cost.items():
        print(f"   {k}: {v}")
