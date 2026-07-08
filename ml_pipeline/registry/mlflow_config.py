"""MLflow configuration and client management."""

import os
from pathlib import Path
from typing import Optional

import mlflow
from mlflow.tracking import MlflowClient
from loguru import logger


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_TRACKING_URI = "file:./mlruns"
DEFAULT_EXPERIMENT_NAME = "fraud_detection_experiments"
DEFAULT_REGISTRY_URI = "sqlite:///mlflow_registry.db"


def setup_mlflow(
    tracking_uri: Optional[str] = None,
    registry_uri: Optional[str] = None,
    experiment_name: Optional[str] = None,
) -> str:
    """
    Configure MLflow tracking and registry.

    Returns:
        Experiment ID
    """
    tracking_uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
    registry_uri = registry_uri or os.getenv("MLFLOW_REGISTRY_URI", DEFAULT_REGISTRY_URI)
    experiment_name = experiment_name or DEFAULT_EXPERIMENT_NAME

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(registry_uri)

    if tracking_uri.startswith("file:"):
        Path(tracking_uri.replace("file:", "")).mkdir(parents=True, exist_ok=True)

    experiment_id = get_or_create_experiment(experiment_name)

    logger.info(f"✅ MLflow configured:")
    logger.info(f"   Tracking: {tracking_uri}")
    logger.info(f"   Registry: {registry_uri}")
    logger.info(f"   Experiment: {experiment_name} (ID: {experiment_id})")

    return experiment_id


def get_or_create_experiment(experiment_name: str) -> str:
    """Get existing experiment or create new one."""
    client = MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name)

    if experiment is None:
        experiment_id = client.create_experiment(name=experiment_name)
        logger.info(f"✅ Created experiment: {experiment_name}")
    else:
        experiment_id = experiment.experiment_id
        logger.info(f"✅ Using experiment: {experiment_name}")

    mlflow.set_experiment(experiment_name)
    return experiment_id


def get_mlflow_client() -> MlflowClient:
    """Get MLflow client instance."""
    return MlflowClient()


def print_mlflow_info() -> None:
    """Print current MLflow configuration."""
    logger.info("=" * 60)
    logger.info("📊 MLflow Configuration")
    logger.info(f"   Tracking: {mlflow.get_tracking_uri()}")
    logger.info(f"   Registry: {mlflow.get_registry_uri()}")

    experiment = mlflow.get_experiment_by_name(DEFAULT_EXPERIMENT_NAME)
    if experiment:
        logger.info(f"   Experiment: {experiment.name}")
    logger.info("=" * 60)


if __name__ == "__main__":
    print("🧪 Testing MLflow Config\n")

    try:
        experiment_id = setup_mlflow()
        print_mlflow_info()
        print(f"\n✅ Experiment ID: {experiment_id}")
    except Exception as e:
        print(f"❌ {e}")
        print("Install MLflow: pip install mlflow")
