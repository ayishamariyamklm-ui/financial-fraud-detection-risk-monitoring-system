"""Track ML experiments with MLflow."""

from pathlib import Path
from typing import Any, Dict, Optional

import mlflow
import mlflow.sklearn
from loguru import logger


class ExperimentTracker:
    """Context manager for tracking experiments."""

    def __init__(
        self,
        run_name: str,
        experiment_name: Optional[str] = None,
        tags: Optional[Dict[str, str]] = None,
        description: Optional[str] = None,
    ):
        self.run_name = run_name
        self.experiment_name = experiment_name
        self.tags = tags or {}
        self.description = description
        self.run = None
        self.run_id = None

    def __enter__(self):
        if self.experiment_name:
            mlflow.set_experiment(self.experiment_name)

        self.run = mlflow.start_run(run_name=self.run_name)
        self.run_id = self.run.info.run_id

        for key, value in self.tags.items():
            mlflow.set_tag(key, value)

        if self.description:
            mlflow.set_tag("mlflow.note.content", self.description)

        logger.info(f"🚀 Started run: {self.run_name} (ID: {self.run_id[:8]}...)")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type:
            logger.error(f"❌ Run failed: {exc_val}")
            mlflow.set_tag("status", "failed")
        else:
            mlflow.set_tag("status", "success")

        mlflow.end_run()
        logger.info(f"✅ Ended run: {self.run_name}")


def log_model_params(params: Dict[str, Any]) -> None:
    """Log hyperparameters to MLflow."""
    for key, value in params.items():
        if value is not None:
            try:
                mlflow.log_param(key, value)
            except Exception as e:
                logger.warning(f"Param {key}: {e}")


def log_model_metrics(metrics: Dict[str, float], step: Optional[int] = None) -> None:
    """Log metrics to MLflow."""
    for key, value in metrics.items():
        if isinstance(value, (int, float)) and value == value:  # skip NaN
            try:
                mlflow.log_metric(key, float(value), step=step)
            except Exception as e:
                logger.warning(f"Metric {key}: {e}")


def log_model_artifacts(artifact_path: str, artifact_dir: str = "artifacts") -> None:
    """Log a file or directory as artifact."""
    path = Path(artifact_path)
    if not path.exists():
        logger.warning(f"Artifact not found: {artifact_path}")
        return

    if path.is_dir():
        mlflow.log_artifacts(artifact_path, artifact_dir)
    else:
        mlflow.log_artifact(artifact_path, artifact_dir)


def log_sklearn_model(
    model: Any,
    artifact_path: str = "model",
    signature: Any = None,
    input_example: Any = None,
    registered_model_name: Optional[str] = None,
) -> str:
    """Log scikit-learn compatible model."""
    import mlflow

    active_run = mlflow.active_run()
    if active_run is None:
        raise RuntimeError("No active MLflow run. Log the model within an ExperimentTracker context.")

    mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path=artifact_path,
        signature=signature,
        input_example=input_example,
        registered_model_name=registered_model_name,
    )
    return f"runs:/{active_run.info.run_id}/{artifact_path}"


def log_xgboost_model(
    model: Any,
    artifact_path: str = "model",
    signature: Any = None,
    input_example: Any = None,
    registered_model_name: Optional[str] = None,
) -> str:
    """Log XGBoost model."""
    import mlflow
    import mlflow.xgboost

    active_run = mlflow.active_run()
    if active_run is None:
        raise RuntimeError("No active MLflow run. Log the model within an ExperimentTracker context.")

    mlflow.xgboost.log_model(
        xgb_model=model,
        artifact_path=artifact_path,
        signature=signature,
        input_example=input_example,
        registered_model_name=registered_model_name,
    )
    return f"runs:/{active_run.info.run_id}/{artifact_path}"


def log_lightgbm_model(
    model: Any,
    artifact_path: str = "model",
    signature: Any = None,
    input_example: Any = None,
    registered_model_name: Optional[str] = None,
) -> str:
    """Log LightGBM model."""
    import mlflow
    import mlflow.lightgbm

    active_run = mlflow.active_run()
    if active_run is None:
        raise RuntimeError("No active MLflow run. Log the model within an ExperimentTracker context.")

    mlflow.lightgbm.log_model(
        lgb_model=model,
        artifact_path=artifact_path,
        signature=signature,
        input_example=input_example,
        registered_model_name=registered_model_name,
    )
    return f"runs:/{active_run.info.run_id}/{artifact_path}"


if __name__ == "__main__":
    print("🧪 Testing Experiment Tracker\n")

    try:
        from ml_pipeline.registry.mlflow_config import setup_mlflow
        setup_mlflow()

        with ExperimentTracker(run_name="test_run", tags={"test": "true"}) as tracker:
            log_model_params({"n_estimators": 100, "max_depth": 8})
            log_model_metrics({"roc_auc": 0.95, "f1_score": 0.88})
            print(f"   Run ID: {tracker.run_id}")

        print("\n✅ Experiment tracking works!")
    except Exception as e:
        print(f"❌ {e}")
