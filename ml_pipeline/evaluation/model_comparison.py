"""Compare multiple fraud detection models."""

from typing import Any, Dict, List

import pandas as pd


def compare_models(models_results: List[Dict[str, Any]]) -> pd.DataFrame:
    """Compare multiple models."""
    rows = []
    for result in models_results:
        row = {"model": result.get("model_name", result.get("model", "Unknown"))}
        row.update({
            k: v for k, v in result.items()
            if isinstance(v, (int, float)) and k not in ("model_name", "model")
        })
        rows.append(row)
    return pd.DataFrame(rows)


def rank_models(
    comparison_df: pd.DataFrame,
    primary_metric: str = "roc_auc",
    ascending: bool = False,
) -> pd.DataFrame:
    """Rank models by primary metric."""
    if primary_metric not in comparison_df.columns:
        raise ValueError(f"'{primary_metric}' not in DataFrame")
    df = comparison_df.sort_values(primary_metric, ascending=ascending).copy()
    df.insert(0, "rank", range(1, len(df) + 1))
    return df.reset_index(drop=True)


def get_best_model(
    comparison_df: pd.DataFrame,
    primary_metric: str = "roc_auc",
) -> Dict[str, Any]:
    """Get best model."""
    ranked = rank_models(comparison_df, primary_metric)
    return {str(k): v for k, v in ranked.iloc[0].items()}


if __name__ == "__main__":
    print("🧪 Testing Model Comparison\n")
    results = [
        {"model": "XGBoost", "roc_auc": 0.96, "f1_score": 0.88, "precision": 0.90, "recall": 0.86},
        {"model": "LightGBM", "roc_auc": 0.95, "f1_score": 0.87, "precision": 0.89, "recall": 0.85},
        {"model": "RandomForest", "roc_auc": 0.94, "f1_score": 0.85, "precision": 0.87, "recall": 0.83},
    ]

    df = compare_models(results)
    ranked = rank_models(df, "roc_auc")
    print(ranked.to_string(index=False))

    best = get_best_model(df)
    print(f"\n🏆 Best: {best['model']} (ROC-AUC: {best['roc_auc']:.4f})")
