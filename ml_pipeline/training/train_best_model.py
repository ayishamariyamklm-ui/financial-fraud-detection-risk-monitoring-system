"""Train the best model with optimal hyperparameters.

Loads best params from tuning or uses defaults,
trains the final model, and saves artifacts.
"""

import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np
import pandas as pd
from loguru import logger
from scipy import sparse
from scipy.sparse import csr_matrix
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"


class BestModelTrainer:
    """Train the final best model."""

    def __init__(
        self,
        model_type: str = "xgboost",
        params: Optional[Dict[str, Any]] = None,
        random_state: int = 42,
    ):
        self.model_type = model_type
        self.params = params or {}
        self.random_state = random_state
        self.model = None
        self.metrics: Dict[str, Any] = {}
        self.train_time: float = 0

    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> "BestModelTrainer":
        """Train final model."""
        logger.info(f"🎓 Training best model: {self.model_type}")

        start = time.time()
        self.model = self._create_model()
        self.model.fit(X_train, y_train)
        self.train_time = time.time() - start

        logger.info(f"   ✅ Trained in {self.train_time:.2f}s")
        return self

    def evaluate(self, X_val: pd.DataFrame, y_val: pd.Series) -> Dict[str, float]:
        """Evaluate on validation/test set."""
        if self.model is None:
            raise RuntimeError("Model not trained.")

        y_pred = np.asarray(self.model.predict(X_val)).ravel()

        if hasattr(self.model, "predict_proba"):
            proba = self.model.predict_proba(X_val)

            # Handle multi-output list-of-arrays
            if isinstance(proba, list):
                converted = []
                for p in proba:
                    if sparse.issparse(p):
                        # Cast through csr_matrix so type-checker recognizes .toarray()
                        converted.append(csr_matrix(p).toarray())
                    else:
                        converted.append(np.asarray(p))
                proba = np.asarray(converted)
                if proba.ndim == 3:
                    proba = proba.reshape(proba.shape[1], proba.shape[2])
            elif sparse.issparse(proba):
                proba = csr_matrix(proba).toarray()
            else:
                proba = np.asarray(proba)

            # Extract positive-class probability
            y_prob = proba if proba.ndim == 1 else proba[:, 1]
            y_prob = np.asarray(y_prob).ravel()
        else:
            # Fallback: use predicted labels if predict_proba not available
            y_prob = np.asarray(self.model.predict(X_val)).ravel()

        self.metrics = {
            "model": self.model_type,
            "roc_auc": float(roc_auc_score(y_val, y_prob)),
            "f1_score": float(f1_score(y_val, y_pred, zero_division=0)),
            "precision": float(precision_score(y_val, y_pred, zero_division=0)),
            "recall": float(recall_score(y_val, y_pred, zero_division=0)),
            "train_time": self.train_time,
        }

        logger.info(
            f"   📊 ROC-AUC: {self.metrics['roc_auc']:.4f} | "
            f"F1: {self.metrics['f1_score']:.4f}"
        )
        return self.metrics

    def save(
        self,
        model_path: Optional[Path] = None,
        metadata_path: Optional[Path] = None,
        X_train: Optional[pd.DataFrame] = None,
    ) -> None:
        """Save model and metadata."""
        MODELS_DIR.mkdir(parents=True, exist_ok=True)

        # Save model
        model_file = model_path or MODELS_DIR / "fraud_detection_model.pkl"
        joblib.dump(self.model, model_file)
        size_mb = model_file.stat().st_size / (1024 * 1024)
        logger.info(f"   💾 Saved: {model_file.name} ({size_mb:.2f} MB)")

        # Save metadata
        meta_file = metadata_path or MODELS_DIR / "model_metadata.json"
        metadata: Dict[str, Any] = {
            "model_name": type(self.model).__name__,
            "model_type": self.model_type,
            "version": "1.0.0",
            "trained_at": datetime.now().isoformat(),
            "params": self.params,
            "metrics": self.metrics,
            "train_time": self.train_time,
        }

        if X_train is not None:
            metadata["features"] = X_train.columns.tolist()
            metadata["feature_count"] = X_train.shape[1]
            metadata["training_samples"] = len(X_train)

        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, default=str)
        logger.info(f"   💾 Saved: {meta_file.name}")

    def _create_model(self):
        """Create model instance."""
        if self.model_type == "xgboost":
            import xgboost as xgb
            defaults = {
                "n_estimators": 300,
                "max_depth": 8,
                "learning_rate": 0.1,
                "eval_metric": "auc",
                "tree_method": "hist",
                "random_state": self.random_state,
                "n_jobs": -1,
            }
            defaults.update(self.params)
            return xgb.XGBClassifier(**defaults)

        elif self.model_type == "lightgbm":
            import lightgbm as lgb
            defaults = {
                "n_estimators": 300,
                "max_depth": -1,
                "learning_rate": 0.05,
                "num_leaves": 63,
                "class_weight": "balanced",
                "verbose": -1,
                "random_state": self.random_state,
                "n_jobs": -1,
            }
            defaults.update(self.params)
            return lgb.LGBMClassifier(**defaults)

        elif self.model_type == "random_forest":
            from sklearn.ensemble import RandomForestClassifier
            defaults = {
                "n_estimators": 200,
                "max_depth": 15,
                "class_weight": "balanced",
                "random_state": self.random_state,
                "n_jobs": -1,
            }
            defaults.update(self.params)
            return RandomForestClassifier(**defaults)

        elif self.model_type == "logistic_regression":
            from sklearn.linear_model import LogisticRegression
            defaults = {
                "class_weight": "balanced",
                "max_iter": 1000,
                "random_state": self.random_state,
                "n_jobs": -1,
            }
            defaults.update(self.params)
            return LogisticRegression(**defaults)

        raise ValueError(f"Unknown model type: {self.model_type}")

    def get_model(self):
        return self.model

    def get_metrics(self) -> Dict[str, float]:
        return self.metrics.copy()


def train_best_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    model_type: str = "xgboost",
    params: Optional[Dict] = None,
    save_model: bool = True,
) -> Dict[str, Any]:
    """Quick train, evaluate, and save best model."""
    trainer = BestModelTrainer(model_type=model_type, params=params)
    trainer.train(X_train, y_train)
    metrics = trainer.evaluate(X_val, y_val)

    if save_model:
        trainer.save(X_train=X_train)

    return {"model": trainer.get_model(), "metrics": metrics}


if __name__ == "__main__":
    sys.path.insert(0, str(PROJECT_ROOT))

    # Robust loader import (handles both ml_pipeline / ml-pipeline folder names)
    try:
        from ml_pipeline.data.data_loader import load_raw_data
    except ImportError:
        import importlib.util

        candidates = [
            PROJECT_ROOT / "ml-pipeline" / "data" / "data_loader.py",
            PROJECT_ROOT / "ml_pipeline" / "data" / "data_loader.py",
        ]
        loader_path = next((p for p in candidates if p.exists()), None)
        if loader_path is None:
            raise ImportError(
                f"Could not locate data_loader.py under {PROJECT_ROOT}"
            )
        spec = importlib.util.spec_from_file_location("data_loader", loader_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to load module from {loader_path}")
        data_loader = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(data_loader)
        load_raw_data = data_loader.load_raw_data

    from sklearn.model_selection import train_test_split

    print("🧪 Testing Best Model Trainer\n")
    df = load_raw_data(nrows=10000)
    y = df["isFraud"]
    X = df.drop(
        columns=["isFraud", "nameOrig", "nameDest", "type", "isFlaggedFraud"]
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    result = train_best_model(
        X_train, y_train, X_val, y_val, model_type="xgboost", save_model=False
    )
    print(f"\n✅ Metrics: {result['metrics']}")
