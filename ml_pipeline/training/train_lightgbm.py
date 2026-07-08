"""LightGBM trainer for fraud detection."""

import time
from pathlib import Path
from typing import Any, Dict, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from loguru import logger
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score


class LightGBMTrainer:
    """Train and evaluate LightGBM."""

    def __init__(
        self,
        n_estimators: int = 300,
        max_depth: int = -1,
        learning_rate: float = 0.05,
        num_leaves: int = 63,
        min_child_samples: int = 20,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_alpha: float = 0,
        reg_lambda: float = 1,
        class_weight: str = "balanced",
        random_state: int = 42,
        n_jobs: int = -1,
        verbose: int = -1,
    ):
        self.params = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
            "num_leaves": num_leaves,
            "min_child_samples": min_child_samples,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
            "reg_alpha": reg_alpha,
            "reg_lambda": reg_lambda,
            "class_weight": class_weight,
            "random_state": random_state,
            "n_jobs": n_jobs,
            "verbose": verbose,
        }
        self.model = None
        self.metrics: Dict[str, Any] = {}
        self.train_time: float = 0

    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> "LightGBMTrainer":
        """Train the model."""
        logger.info("🎓 Training LightGBM...")
        logger.info(
            f"   Trees: {self.params['n_estimators']} | LR: {self.params['learning_rate']} | Leaves: {self.params['num_leaves']}"
        )

        start = time.time()
        self.model = lgb.LGBMClassifier(**self.params)
        self.model.fit(X_train, y_train)
        self.train_time = time.time() - start

        logger.info(f"   ✅ Trained in {self.train_time:.2f}s")
        return self

    def evaluate(self, X_val: pd.DataFrame, y_val: pd.Series) -> Dict[str, float]:
        """Evaluate on validation set."""
        if self.model is None:
            raise RuntimeError("Model not trained.")

        y_pred_raw = self.model.predict(X_val)
        y_pred = np.asarray(y_pred_raw).ravel()
        # predict_proba may return different array-like types (dense ndarray or sparse matrix).
        # Convert to numpy array first and then safely get the positive-class probability.
        y_prob_raw = self.model.predict_proba(X_val)
        y_prob_arr = np.asarray(y_prob_raw)
        if y_prob_arr.ndim == 1:
            y_prob = y_prob_arr
        else:
            # If there are two columns, second column is probability for positive class
            if y_prob_arr.shape[1] > 1:
                y_prob = y_prob_arr[:, 1]
            else:
                y_prob = y_prob_arr.ravel()

        self.metrics = {
            "model": "LightGBM",
            "roc_auc": float(roc_auc_score(y_val, y_prob)),
            "f1_score": float(f1_score(y_val, y_pred, zero_division=0)),
            "precision": float(precision_score(y_val, y_pred, zero_division=0)),
            "recall": float(recall_score(y_val, y_pred, zero_division=0)),
            "train_time": self.train_time,
        }

        logger.info(
            f"   📊 ROC-AUC: {self.metrics['roc_auc']:.4f} | F1: {self.metrics['f1_score']:.4f}"
        )
        return self.metrics

    def get_feature_importance(self, feature_names: list) -> pd.DataFrame:
        if self.model is None:
            return pd.DataFrame()
        return pd.DataFrame(
            {
                "feature": feature_names,
                "importance": self.model.feature_importances_,
            }
        ).sort_values("importance", ascending=False)

    def get_model(self):
        return self.model

    def get_metrics(self) -> Dict[str, float]:
        return self.metrics.copy()

    def get_params(self) -> Dict[str, Any]:
        return self.params.copy()


def train_lightgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    **kwargs,
) -> Tuple[Any, Dict[str, float]]:
    """Quick train and evaluate."""
    trainer = LightGBMTrainer(**kwargs)
    trainer.train(X_train, y_train)
    metrics = trainer.evaluate(X_val, y_val)
    return trainer.get_model(), metrics


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from ml_pipeline.data.data_loader import load_raw_data
    from sklearn.model_selection import train_test_split

    print("🧪 Testing LightGBM\n")
    df = load_raw_data(nrows=10000)
    y = df["isFraud"]
    X = df.drop(columns=["isFraud", "nameOrig", "nameDest", "type", "isFlaggedFraud"])
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    model, metrics = train_lightgbm(X_train, y_train, X_val, y_val, n_estimators=50)
    print(f"\n✅ Metrics: {metrics}")
