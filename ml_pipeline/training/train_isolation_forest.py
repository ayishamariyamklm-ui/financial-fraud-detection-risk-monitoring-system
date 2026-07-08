"""Isolation Forest trainer for fraud detection (anomaly detection)."""

import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score


class IsolationForestTrainer:
    """Train and evaluate Isolation Forest."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_samples: str = "auto",
        contamination: float = 0.01,
        max_features: float = 1.0,
        bootstrap: bool = False,
        random_state: int = 42,
        n_jobs: int = -1,
    ):
        self.params = {
            "n_estimators": n_estimators,
            "max_samples": max_samples,
            "contamination": contamination,
            "max_features": max_features,
            "bootstrap": bootstrap,
            "random_state": random_state,
            "n_jobs": n_jobs,
        }
        self.model = None
        self.metrics: Dict[str, Any] = {}
        self.train_time: float = 0

    def train(self, X_train: pd.DataFrame, y_train: Optional[pd.Series] = None) -> "IsolationForestTrainer":
        """Train the model (unsupervised — y_train ignored)."""
        logger.info("🎓 Training Isolation Forest...")
        logger.info(f"   Trees: {self.params['n_estimators']} | Contamination: {self.params['contamination']}")

        start = time.time()
        self.model = IsolationForest(**self.params)
        self.model.fit(X_train)
        self.train_time = time.time() - start

        logger.info(f"   ✅ Trained in {self.train_time:.2f}s")
        return self

    def evaluate(self, X_val: pd.DataFrame, y_val: pd.Series) -> Dict[str, float]:
        """Evaluate on validation set."""
        if self.model is None:
            raise RuntimeError("Model not trained.")

        y_pred_raw = self.model.predict(X_val)
        # IsolationForest: -1 = anomaly (fraud), 1 = normal
        y_pred = np.where(y_pred_raw == -1, 1, 0)

        # Get anomaly scores for ROC-AUC
        scores = self.model.decision_function(X_val)
        y_prob = 1 / (1 + np.exp(scores))  # Convert to probability-like

        self.metrics = {
            "model": "IsolationForest",
            "roc_auc": float(roc_auc_score(y_val, y_prob)),
            "f1_score": float(f1_score(y_val, y_pred, zero_division=0)),
            "precision": float(precision_score(y_val, y_pred, zero_division=0)),
            "recall": float(recall_score(y_val, y_pred, zero_division=0)),
            "train_time": self.train_time,
        }

        logger.info(f"   📊 ROC-AUC: {self.metrics['roc_auc']:.4f} | F1: {self.metrics['f1_score']:.4f}")
        return self.metrics

    def get_model(self):
        return self.model

    def get_metrics(self) -> Dict[str, float]:
        return self.metrics.copy()

    def get_params(self) -> Dict[str, Any]:
        return self.params.copy()


def train_isolation_forest(
    X_train: pd.DataFrame, y_train: pd.Series,
    X_val: pd.DataFrame, y_val: pd.Series,
    **kwargs,
) -> Tuple[Any, Dict[str, float]]:
    """Quick train and evaluate."""
    trainer = IsolationForestTrainer(**kwargs)
    trainer.train(X_train)
    metrics = trainer.evaluate(X_val, y_val)
    return trainer.get_model(), metrics


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from ml_pipeline.data.data_loader import load_raw_data
    from sklearn.model_selection import train_test_split

    print("🧪 Testing Isolation Forest\n")
    df = load_raw_data(nrows=10000)
    y = df["isFraud"]
    X = df.drop(columns=["isFraud", "nameOrig", "nameDest", "type", "isFlaggedFraud"])
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    model, metrics = train_isolation_forest(X_train, y_train, X_val, y_val, n_estimators=50)
    print(f"\n✅ Metrics: {metrics}")
