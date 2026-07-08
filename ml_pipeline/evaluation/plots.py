"""Visualization plots for model evaluation.

Saves only to reports/figures/ per YOUR structure:
- confusion_matrix.png
- roc_curve.png
- precision_recall_curve.png
- feature_importance.png
"""

from pathlib import Path
from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import auc, confusion_matrix, precision_recall_curve, roc_curve
from matplotlib.container import BarContainer

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 100
plt.rcParams["savefig.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"


def plot_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray,
    model_name: str = "Model",
    save_path: Optional[str] = None,
    show: bool = False,
) -> None:
    """Plot confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Not Fraud", "Fraud"],
        yticklabels=["Not Fraud", "Fraud"],
        ax=ax, annot_kws={"size": 14, "weight": "bold"},
    )
    ax.set_title(f"Confusion Matrix - {model_name}", fontsize=16, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_xlabel("Predicted Label", fontsize=12)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path)
    if show:
        plt.show()
    plt.close()


def plot_roc_curve(
    y_true: np.ndarray, y_prob: np.ndarray,
    model_name: str = "Model",
    save_path: Optional[str] = None,
    show: bool = False,
) -> None:
    """Plot ROC curve."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, color="#e74c3c", lw=2, label=f"ROC (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--", label="Random")
    ax.fill_between(fpr, tpr, alpha=0.2, color="#e74c3c")
    ax.set_xlim((0, 1))
    ax.set_ylim((0, 1.05))
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title(f"ROC Curve - {model_name}", fontsize=16, fontweight="bold")
    ax.legend(loc="lower right", fontsize=11)
    ax.grid(alpha=0.3)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path)
    if show:
        plt.show()
    plt.close()


def plot_precision_recall_curve(
    y_true: np.ndarray, y_prob: np.ndarray,
    model_name: str = "Model",
    save_path: Optional[str] = None,
    show: bool = False,
) -> None:
    """Plot Precision-Recall curve."""
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = auc(recall, precision)
    baseline = y_true.mean()

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(recall, precision, color="green", lw=2, label=f"PR (AUC = {pr_auc:.4f})")
    ax.axhline(y=baseline, color="red", linestyle="--", label=f"Baseline ({baseline:.4f})")
    ax.fill_between(recall, precision, alpha=0.2, color="green")
    ax.set_xlim((0, 1))
    ax.set_ylim((0, 1.05))
    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title(f"Precision-Recall Curve - {model_name}", fontsize=16, fontweight="bold")
    ax.legend(loc="lower left", fontsize=11)
    ax.grid(alpha=0.3)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path)
    if show:
        plt.show()
    plt.close()


def plot_feature_importance(
    feature_names: List[str],
    importances: np.ndarray,
    top_n: int = 20,
    model_name: str = "Model",
    save_path: Optional[str] = None,
    show: bool = False,
) -> None:
    """Plot feature importance."""
    df = pd.DataFrame({"Feature": feature_names, "Importance": importances})
    df = df.sort_values("Importance", ascending=True).tail(top_n)

    fig, ax = plt.subplots(figsize=(10, max(6, top_n * 0.3)))
    # use get_cmap to obtain colormap (avoids static analysis attribute issue)
    cmap = plt.get_cmap("viridis")
    colors = cmap(np.linspace(0.3, 0.9, len(df)))
    ax.barh(df["Feature"], df["Importance"], color=colors, edgecolor="black")
    ax.set_title(f"Top {top_n} Feature Importance - {model_name}", fontsize=16, fontweight="bold")
    ax.set_xlabel("Importance", fontsize=12)
    ax.grid(alpha=0.3, axis="x")

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path)
    if show:
        plt.show()
    plt.close()


def plot_model_comparison(
    comparison_df: pd.DataFrame,
    metrics: Optional[List[str]] = None,
    save_path: Optional[str] = None,
    show: bool = False,
) -> None:
    """Plot side-by-side model comparison."""
    if metrics is None:
        metrics = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]

    available = [m for m in metrics if m in comparison_df.columns]
    df_plot = comparison_df[["model"] + available].set_index("model")

    fig, ax = plt.subplots(figsize=(12, 6))
    df_plot.plot(kind="bar", ax=ax, edgecolor="black", width=0.8)
    ax.set_title("Model Performance Comparison", fontsize=16, fontweight="bold")
    ax.set_ylabel("Score", fontsize=12)
    ax.set_xlabel("Model", fontsize=12)
    ax.legend(loc="lower right", fontsize=10)
    ax.set_ylim((0, 1.05))
    ax.grid(alpha=0.3, axis="y")
    plt.xticks(rotation=15, ha="right")

    for container in ax.containers:
        # bar_label expects BarContainer; filter other container types (e.g., ErrorbarContainer)
        if isinstance(container, BarContainer):
            ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path)
    if show:
        plt.show()
    plt.close()


def plot_probability_distribution(
    y_true: np.ndarray, y_prob: np.ndarray,
    model_name: str = "Model",
    save_path: Optional[str] = None,
    show: bool = False,
) -> None:
    """Plot prediction probability distribution by class."""
    fig, ax = plt.subplots(figsize=(10, 6))

    sns.histplot(y_prob[y_true == 0], bins=50, color="green", label="Not Fraud", alpha=0.6, kde=True, ax=ax)
    sns.histplot(y_prob[y_true == 1], bins=50, color="red", label="Fraud", alpha=0.6, kde=True, ax=ax)

    ax.set_title(f"Prediction Probability Distribution - {model_name}", fontsize=16, fontweight="bold")
    ax.set_xlabel("Predicted Probability", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path)
    if show:
        plt.show()
    plt.close()


if __name__ == "__main__":
    print("🧪 Testing Evaluation Plots\n")

    np.random.seed(42)
    y_true = np.array([0]*90 + [1]*10)
    y_pred = np.array([0]*85 + [1]*5 + [1]*8 + [0]*2)
    y_prob = np.random.rand(100)
    y_prob[90:] += 0.3
    y_prob = np.clip(y_prob, 0, 1)

    features = [f"feature_{i}" for i in range(20)]
    importances = np.random.rand(20)

    # Test each plot (show only, don't save)
    plot_confusion_matrix(y_true, y_pred, "Test Model", show=True)
    plot_roc_curve(y_true, y_prob, "Test Model", show=True)
    plot_precision_recall_curve(y_true, y_prob, "Test Model", show=True)
    plot_feature_importance(features, importances, model_name="Test Model", show=True)

    print("✅ All plots rendered successfully!")
