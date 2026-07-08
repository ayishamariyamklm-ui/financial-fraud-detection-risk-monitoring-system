"""SHAP-based model explainability for fraud detection."""

import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger

warnings.filterwarnings("ignore")

plt.rcParams["figure.dpi"] = 100
plt.rcParams["savefig.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"


class ShapExplainer:
    """SHAP explainer for fraud detection models."""

    def __init__(self, model, X_background: Optional[pd.DataFrame] = None, explainer_type: str = "auto"):
        import shap

        self.model = model
        self.X_background = X_background
        self.feature_names = X_background.columns.tolist() if X_background is not None else None

        module = type(model).__module__
        tree_modules = ["xgboost", "lightgbm", "sklearn.ensemble", "sklearn.tree", "catboost"]
        is_tree = any(t in module for t in tree_modules)

        if explainer_type == "auto":
            explainer_type = "tree" if is_tree else "kernel"

        logger.info(f"🔍 SHAP {explainer_type} explainer")

        if explainer_type == "tree":
            self.explainer = shap.TreeExplainer(model)
        elif explainer_type == "kernel":
            if X_background is None:
                raise ValueError("X_background is required for KernelExplainer")
            bg = shap.sample(X_background, min(100, len(X_background)))
            fn = model.predict_proba if hasattr(model, "predict_proba") else model.predict
            self.explainer = shap.KernelExplainer(fn, bg)
        else:
            raise ValueError(f"Unknown: {explainer_type}")

    def compute_shap_values(self, X: pd.DataFrame, class_index: int = 1) -> np.ndarray:
        """Compute SHAP values."""
        logger.info(f"⚙️  Computing SHAP for {len(X)} samples...")
        shap_values = self.explainer.shap_values(X)

        if isinstance(shap_values, list):
            shap_values = shap_values[class_index]
        elif shap_values.ndim == 3:
            shap_values = shap_values[:, :, class_index]

        logger.info(f"✅ Shape: {shap_values.shape}")
        return shap_values

    def get_expected_value(self, class_index: int = 1) -> float:
        expected = getattr(self.explainer, "expected_value", None)
        if expected is None:
            raise ValueError("Expected value is unavailable from SHAP explainer")

        if isinstance(expected, np.ndarray):
            expected = expected.tolist()

        if isinstance(expected, list):
            if len(expected) == 0:
                raise ValueError("SHAP explainer expected value is empty")
            index = class_index if len(expected) > class_index else 0
            return float(expected[index])

        if isinstance(expected, (int, float, np.integer, np.floating)):
            return float(expected)

        raise TypeError(f"Unsupported SHAP expected value type: {type(expected).__name__}")

    def get_feature_importance(self, shap_values: np.ndarray, feature_names: Optional[List[str]] = None) -> pd.DataFrame:
        if feature_names is None:
            feature_names = self.feature_names
        importance = np.abs(shap_values).mean(axis=0)
        return pd.DataFrame({
            "feature": feature_names,
            "importance": importance,
            "importance_pct": (importance / importance.sum() * 100),
        }).sort_values("importance", ascending=False).reset_index(drop=True)


def explain_single_prediction(
    explainer: ShapExplainer, X_sample: pd.DataFrame,
    model=None, top_n: int = 10,
) -> Dict[str, Any]:
    """Explain a single prediction."""
    if len(X_sample) > 1:
        X_sample = X_sample.head(1)

    shap_values = explainer.compute_shap_values(X_sample)
    expected = explainer.get_expected_value()

    prob = None
    pred_class = None
    if model is not None:
        try:
            if hasattr(model, "predict_proba"):
                prob = float(model.predict_proba(X_sample)[0, 1])
            pred_class = int(model.predict(X_sample)[0])
        except Exception:
            pass

    features = X_sample.columns.tolist()
    values = X_sample.iloc[0].values
    sv = shap_values[0]

    contributions = []
    for i, name in enumerate(features):
        val = values[i]
        contributions.append({
            "feature": name,
            "value": float(val) if isinstance(val, (int, float, np.number)) else str(val),
            "shap_value": float(sv[i]),
            "impact": "increases fraud risk" if sv[i] > 0 else "decreases fraud risk",
        })

    contributions.sort(key=lambda x: abs(x["shap_value"]), reverse=True)

    return {
        "expected_value": expected,
        "shap_sum": float(np.sum(sv)),
        "predicted_score": expected + float(np.sum(sv)),
        "prediction_probability": prob,
        "prediction_class": pred_class,
        "top_contributions": contributions[:top_n],
        "shap_values": sv.tolist(),
        "feature_names": features,
    }


def explain_batch_predictions(
    explainer: ShapExplainer, X: pd.DataFrame,
    model=None, sample_size: Optional[int] = None,
) -> Dict[str, Any]:
    """Explain batch predictions."""
    if sample_size and len(X) > sample_size:
        X = X.sample(n=sample_size, random_state=42)

    shap_values = explainer.compute_shap_values(X)
    expected = explainer.get_expected_value()
    importance = explainer.get_feature_importance(shap_values, X.columns.tolist())

    predictions = None
    if model and hasattr(model, "predict_proba"):
        try:
            predictions = model.predict_proba(X)[:, 1]
        except Exception:
            pass

    return {
        "shap_values": shap_values,
        "expected_value": expected,
        "feature_importance": importance,
        "X": X,
        "predictions": predictions,
        "n_samples": len(X),
    }


def plot_shap_summary(
    shap_values: np.ndarray, X: pd.DataFrame,
    max_display: int = 20, plot_type: str = "dot",
    save_path: Optional[str] = None, show: bool = False,
) -> None:
    """SHAP summary plot."""
    import shap

    plt.figure(figsize=(10, max(6, max_display * 0.35)))
    shap.summary_plot(shap_values, X, max_display=max_display, plot_type=plot_type, show=False)
    plt.title("SHAP Summary", fontsize=14, fontweight="bold", pad=20)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path)
        logger.info(f"✅ Saved: {save_path}")
    if show:
        plt.show()
    plt.close()


def get_top_features(
    shap_values: np.ndarray, feature_names: List[str], top_n: int = 20,
) -> pd.DataFrame:
    """Get top N important features."""
    importance = np.abs(shap_values).mean(axis=0)
    total = importance.sum()
    return pd.DataFrame({
        "rank": range(1, len(feature_names) + 1),
        "feature": feature_names,
        "mean_abs_shap": importance,
        "importance_pct": (importance / total * 100) if total > 0 else 0,
    }).sort_values("mean_abs_shap", ascending=False).head(top_n).reset_index(drop=True)


def generate_shap_report(
    top_features: pd.DataFrame, single_explanation: Dict[str, Any],
    batch_size: int, output_path: str,
) -> None:
    """Generate SHAP report (not used — report goes to model_evaluation_report.md)."""
    pass  # Reports handled by notebooks per YOUR structure


if __name__ == "__main__":
    import sys

    print("🧪 Testing SHAP Explainer\n")

    try:
        import joblib
        model = joblib.load(PROJECT_ROOT / "models" / "fraud_detection_model.pkl")
        test_df = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "test_data.csv", nrows=100)

        y = test_df["isFraud"].values
        X = test_df.drop(columns=["isFraud"])
        for col in X.select_dtypes("bool").columns:
            X[col] = X[col].astype(int)

        explainer = ShapExplainer(model, X)
        shap_values = explainer.compute_shap_values(X)

        top = get_top_features(shap_values, X.columns.tolist(), top_n=10)
        print("🏆 Top 10 Features:")
        print(top.to_string(index=False))

        exp = explain_single_prediction(explainer, X.head(1), model)
        print(f"\n📊 Single prediction:")
        print(f"   Expected: {exp['expected_value']:.4f}")
        print(f"   Predicted: {exp['predicted_score']:.4f}")
        if exp["prediction_probability"]:
            print(f"   Probability: {exp['prediction_probability']:.4f}")

    except FileNotFoundError as e:
        print(f"❌ {e}")
        print("Run: python scripts/train_all_models.py")
    except ImportError:
        print("❌ SHAP not installed. pip install shap")
