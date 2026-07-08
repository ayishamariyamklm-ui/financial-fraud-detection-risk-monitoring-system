"""Logistic Regression trainer for fraud detection."""

import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler


class LogisticRegressionTrainer:
    """Train and evaluate Logistic Regression."""

    def __init__(
        self,
        penalty: str = "l2",
        C: float = 1.0,
        solver: str = "lbfgs",
        max_iter: int = 1000,
        class_weight: str = "balanced",
        random_state: int = 42,
        n_jobs: int = -1,
    ):
        self.params = {
            "penalty": penalty,
            "C": C,
            "solver": solver,
            "max_iter": max_iter,
            "class_weight": class_weight,
            "random_state": random_state,
            "n_jobs": n_jobs,
        }
        self.model = None
        self.scaler = None
        self.metrics: Dict[str, Any] = {}
        self.train_time: float = 0

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        scale: bool = True,
    ) -> "LogisticRegressionTrainer":
        """Train the model."""
        logger.info("🎓 Training Logistic Regression...")
        logger.info(f"   Params: C={self.params['C']}, penalty={self.params['penalty']}")

        start = time.time()

        if scale:
            self.scaler = StandardScaler()
            X_train_processed = self.scaler.fit_transform(X_train)
        else:
            X_train_processed = X_train

        self.model = LogisticRegression(**self.params)
        self.model.fit(X_train_processed, y_train)

        self.train_time = time.time() - start
        logger.info(f"   ✅ Trained in {self.train_time:.2f}s")

        return self

    def evaluate(
        self,
        X_val: pd.DataFrame,
        y_val: pd.Series,
    ) -> Dict[str, float]:
        """Evaluate on validation set."""
        if self.model is None:
            raise RuntimeError("Model not trained. Call train() first.")

        X_processed = self.scaler.transform(X_val) if self.scaler else X_val

        y_pred = self.model.predict(X_processed)
        y_prob = self.model.predict_proba(X_processed)[:, 1]

        self.metrics = {
            "model": "LogisticRegression",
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

    def get_scaler(self):
        return self.scaler

    def get_metrics(self) -> Dict[str, float]:
        return self.metrics.copy()

    def get_params(self) -> Dict[str, Any]:
        return self.params.copy()


def train_logistic_regression(
    X_train: pd.DataFrame, y_train: pd.Series,
    X_val: pd.DataFrame, y_val: pd.Series,
    **kwargs,
) -> Tuple[Any, Dict[str, float]]:
    """Quick train and evaluate."""
    trainer = LogisticRegressionTrainer(**kwargs)
    trainer.train(X_train, y_train)
    metrics = trainer.evaluate(X_val, y_val)
    return trainer.get_model(), metrics


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from ml_pipeline.data.data_loader import load_raw_data
    from sklearn.model_selection import train_test_split

    print("🧪 Testing Logistic Regression\n")
    df = load_raw_data(nrows=10000)

    y = df["isFraud"]
    X = df.drop(columns=["isFraud", "nameOrig", "nameDest", "type", "isFlaggedFraud"])

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    model, metrics = train_logistic_regression(X_train, y_train, X_val, y_val)
    print(f"\n✅ Metrics: {metrics}")
