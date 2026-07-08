"""Hyperparameter tuning using Optuna."""

import sys
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False
    logger.warning("⚠️  Optuna not installed. pip install optuna")


class HyperparameterTuner:
    """Hyperparameter tuning with Optuna."""

    def __init__(
        self,
        model_type: str = "xgboost",
        n_trials: int = 50,
        timeout_seconds: int = 3600,
        cv_folds: int = 5,
        metric: str = "roc_auc",
        direction: str = "maximize",
        random_state: int = 42,
        n_jobs: int = -1,
    ):
        if not OPTUNA_AVAILABLE:
            raise ImportError("Optuna required. pip install optuna")

        self.model_type = model_type
        self.n_trials = n_trials
        self.timeout_seconds = timeout_seconds
        self.cv_folds = cv_folds
        self.metric = metric
        self.direction = direction
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.best_params: Dict[str, Any] = {}
        self.best_score: float = 0.0
        self.study = None

    def tune(
        self, X: pd.DataFrame, y: pd.Series
    ) -> Dict[str, Any]:
        """Run hyperparameter tuning."""
        logger.info(f"🔍 Tuning {self.model_type}...")
        logger.info(f"   Trials: {self.n_trials} | CV: {self.cv_folds} | Metric: {self.metric}")

        def objective(trial):
            params = self._get_search_space(trial)
            model = self._create_model(params)

            cv = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=self.random_state)
            scores = []

            for train_idx, val_idx in cv.split(X, y):
                X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
                y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

                model.fit(X_train, y_train)

                if callable(getattr(model, "predict_proba", None)):
                    proba = model.predict_proba(X_val)
                    y_prob = np.asarray(proba)[:, 1]
                else:
                    decision_fn = getattr(model, "decision_function", None)
                    if callable(decision_fn):
                        scores_raw = decision_fn(X_val)
                        y_prob = 1 / (1 + np.exp(-np.asarray(scores_raw)))
                    else:
                        raise AttributeError(
                            f"Model {type(model).__name__} does not support probability estimates"
                        )

                score = roc_auc_score(y_val, y_prob)
                scores.append(score)

            # optuna expects a native Python float (or sequence of floats)
            return float(np.mean(scores))

        self.study = optuna.create_study(direction=self.direction)
        self.study.optimize(
            objective,
            n_trials=self.n_trials,
            timeout=self.timeout_seconds,
            show_progress_bar=True,
        )

        self.best_params = self.study.best_params
        self.best_score = self.study.best_value

        logger.info(f"   ✅ Best {self.metric}: {self.best_score:.4f}")
        logger.info(f"   ✅ Best params: {self.best_params}")

        return self.best_params

    def _get_search_space(self, trial) -> Dict[str, Any]:
        """Get search space for model type."""
        if self.model_type == "xgboost":
            return {
                "n_estimators": trial.suggest_int("n_estimators", 50, 500),
                "max_depth": trial.suggest_int("max_depth", 3, 12),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
                "gamma": trial.suggest_float("gamma", 0, 5),
                "reg_alpha": trial.suggest_float("reg_alpha", 0, 10),
                "reg_lambda": trial.suggest_float("reg_lambda", 0, 10),
            }
        elif self.model_type == "lightgbm":
            return {
                "n_estimators": trial.suggest_int("n_estimators", 50, 500),
                "max_depth": trial.suggest_int("max_depth", -1, 15),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 15, 127),
                "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 0, 10),
                "reg_lambda": trial.suggest_float("reg_lambda", 0, 10),
            }
        elif self.model_type == "random_forest":
            return {
                "n_estimators": trial.suggest_int("n_estimators", 50, 500),
                "max_depth": trial.suggest_int("max_depth", 5, 30),
                "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            }
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

    def _create_model(self, params: Dict[str, Any]):
        """Create model with given params."""
        if self.model_type == "xgboost":
            import xgboost as xgb
            return xgb.XGBClassifier(
                **params, eval_metric="auc", tree_method="hist",
                random_state=self.random_state, n_jobs=self.n_jobs,
            )
        elif self.model_type == "lightgbm":
            import lightgbm as lgb
            return lgb.LGBMClassifier(
                **params, class_weight="balanced", verbose=-1,
                random_state=self.random_state, n_jobs=self.n_jobs,
            )
        elif self.model_type == "random_forest":
            from sklearn.ensemble import RandomForestClassifier
            return RandomForestClassifier(
                **params, class_weight="balanced",
                random_state=self.random_state, n_jobs=self.n_jobs,
            )
        raise ValueError(f"Unknown: {self.model_type}")

    def get_best_params(self) -> Dict[str, Any]:
        return self.best_params.copy()

    def get_best_score(self) -> float:
        return self.best_score


def tune_hyperparameters(
    X: pd.DataFrame, y: pd.Series,
    model_type: str = "xgboost",
    n_trials: int = 50,
    **kwargs,
) -> Dict[str, Any]:
    """Quick tuning."""
    tuner = HyperparameterTuner(model_type=model_type, n_trials=n_trials, **kwargs)
    return tuner.tune(X, y)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from ml_pipeline.data.data_loader import load_raw_data

    print("🧪 Testing Hyperparameter Tuning\n")

    if not OPTUNA_AVAILABLE:
        print("❌ Optuna not installed. pip install optuna")
    else:
        df = load_raw_data(nrows=5000)
        y = df["isFraud"]
        X = df.drop(columns=["isFraud", "nameOrig", "nameDest", "type", "isFlaggedFraud"])

        best = tune_hyperparameters(X, y, model_type="xgboost", n_trials=5)
        print(f"\n✅ Best params: {best}")
