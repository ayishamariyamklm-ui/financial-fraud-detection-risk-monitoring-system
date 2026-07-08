"""Model Performance Drift Detection."""

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np
from numpy.typing import ArrayLike
import pandas as pd
from loguru import logger
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class ModelDriftDetector:
    def __init__(self, model_path: Path, thresholds: Optional[Dict[str, float]] = None):
        self.model_path = model_path
        self.model = None
        self.baseline = None
        self.thresholds = thresholds or {"accuracy": 0.85, "precision": 0.75, "recall": 0.75, "f1_score": 0.75, "roc_auc": 0.85}
        self._load()

    def _load(self):
        if self.model_path.exists():
            self.model = joblib.load(self.model_path)
            logger.info(f"✅ Model: {type(self.model).__name__}")

        perf_path = PROJECT_ROOT / "models" / "model_performance.json"
        if perf_path.exists():
            with open(perf_path) as f:
                self.baseline = json.load(f).get("best_metrics", {})

    def evaluate(self, X: pd.DataFrame, y: Any) -> Dict[str, float]:
        if self.model is None: return {}
        try:
            y_arr = np.asarray(y)
            yp = self.model.predict(X)
            metrics = {"accuracy": float(accuracy_score(y_arr, yp)), "precision": float(precision_score(y_arr, yp, zero_division=0)),
                       "recall": float(recall_score(y_arr, yp, zero_division=0)), "f1_score": float(f1_score(y_arr, yp, zero_division=0))}
            if hasattr(self.model, "predict_proba"):
                metrics["roc_auc"] = float(roc_auc_score(y_arr, self.model.predict_proba(X)[:, 1]))
            return metrics
        except Exception as e:
            logger.error(f"❌ {e}")
            return {}

    def detect(self, X: pd.DataFrame, y: Any) -> Dict[str, Any]:
        if not self.baseline: return {"error": "No baseline"}

        current = self.evaluate(X, y)
        if not current: return {"error": "Evaluation failed"}

        degradation = {}
        drifted = []

        for metric, val in current.items():
            base = self.baseline.get(metric, 0)
            drop = base - val
            threshold = self.thresholds.get(metric, 0.05)
            below = val < threshold
            sig_drop = drop > 0.05

            degradation[metric] = {"baseline": round(base, 4), "current": round(val, 4), "drop": round(drop, 4), "below_threshold": below, "significant_drop": sig_drop}

            if below or sig_drop: drifted.append(metric)

        return {"timestamp": datetime.utcnow().isoformat(), "sample_size": len(X), "baseline": self.baseline, "current": current,
                "degradation": degradation, "drifted_metrics": drifted, "is_drifted": len(drifted) > 0, "requires_retraining": len(drifted) >= 2}


if __name__ == "__main__":
    print("🧪 Testing Model Drift Detector\n")

    model_path = PROJECT_ROOT / "models" / "fraud_detection_model.pkl"
    test_path = PROJECT_ROOT / "data" / "processed" / "test_data.csv"

    if not model_path.exists() or not test_path.exists():
        print("❌ Model or test data not found")
        print("Run: python scripts/train_all_models.py")
        sys.exit(0)

    df = pd.read_csv(test_path)
    y = df["isFraud"].values
    X = df.drop(columns=["isFraud"])
    for col in X.select_dtypes("bool").columns: X[col] = X[col].astype(int)

    detector = ModelDriftDetector(model_path)
    results = detector.detect(X, y)

    if "error" in results:
        print(f"❌ {results['error']}")
    else:
        print(f"Drifted: {results['drifted_metrics']}")
        print(f"Retrain: {results['requires_retraining']}")
        for m, d in results["degradation"].items():
            icon = "🚨" if d["below_threshold"] else "✅"
            print(f"  {icon} {m}: {d['baseline']:.4f} → {d['current']:.4f} (drop: {d['drop']:.4f})")
