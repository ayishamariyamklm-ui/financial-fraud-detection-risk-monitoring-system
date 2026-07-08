"""Model registry for versioning and managing production models."""

from datetime import datetime
from typing import Any, Dict, List, Optional

import mlflow
from mlflow.tracking import MlflowClient
from mlflow.exceptions import MlflowException
from loguru import logger


class ModelStage:
    NONE = "None"
    STAGING = "Staging"
    PRODUCTION = "Production"
    ARCHIVED = "Archived"


class ModelRegistry:
    """Manage model versions and lifecycle."""

    def __init__(self, model_name: str = "fraud_detection_model"):
        self.model_name = model_name
        self.client = MlflowClient()

    def register(
        self, model_uri: str,
        tags: Optional[Dict[str, str]] = None,
        description: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Register a model version."""
        try:
            mv = mlflow.register_model(model_uri=model_uri, name=self.model_name, tags=tags)

            if description:
                self.client.update_model_version(
                    name=self.model_name, version=mv.version, description=description,
                )

            logger.info(f"✅ Registered: {self.model_name} v{mv.version}")

            return {
                "name": mv.name,
                "version": mv.version,
                "run_id": mv.run_id,
                "current_stage": mv.current_stage,
                "creation_timestamp": mv.creation_timestamp,
            }
        except MlflowException as e:
            logger.error(f"❌ Registration failed: {e}")
            raise

    def promote(
        self, version: int,
        stage: str = ModelStage.PRODUCTION,
        archive_existing: bool = True,
    ) -> None:
        """Promote model version to a stage."""
        try:
            self.client.transition_model_version_stage(
                name=self.model_name, version=str(version),
                stage=stage, archive_existing_versions=archive_existing,
            )
            logger.info(f"✅ Promoted {self.model_name} v{version} → {stage}")
        except MlflowException as e:
            logger.error(f"❌ Promotion failed: {e}")
            raise

    def get_all_versions(self) -> List[Dict[str, Any]]:
        """Get all versions."""
        try:
            versions = self.client.search_model_versions(f"name='{self.model_name}'")
            return [{
                "version": v.version,
                "stage": v.current_stage,
                "run_id": v.run_id,
                "creation_timestamp": v.creation_timestamp,
                "tags": v.tags,
            } for v in versions]
        except MlflowException as e:
            logger.error(f"❌ {e}")
            return []

    def get_latest_version(self, stage: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Get latest version, optionally by stage."""
        try:
            if stage:
                versions = self.client.get_latest_versions(self.model_name, stages=[stage])
            else:
                versions = self.client.get_latest_versions(self.model_name)

            if not versions:
                return None

            v = versions[0]
            return {
                "version": v.version,
                "stage": v.current_stage,
                "run_id": v.run_id,
                "creation_timestamp": v.creation_timestamp,
            }
        except MlflowException as e:
            logger.error(f"❌ {e}")
            return None

    def get_production_version(self) -> Optional[Dict[str, Any]]:
        """Get current production model."""
        return self.get_latest_version(stage=ModelStage.PRODUCTION)

    def archive_version(self, version: int) -> None:
        """Archive a model version."""
        self.promote(version, ModelStage.ARCHIVED, archive_existing=False)

    def delete_version(self, version: int) -> None:
        """Delete a model version."""
        try:
            self.client.delete_model_version(name=self.model_name, version=str(version))
            logger.info(f"🗑️ Deleted {self.model_name} v{version}")
        except MlflowException as e:
            logger.error(f"❌ {e}")

    def add_tags(self, version: int, tags: Dict[str, str]) -> None:
        """Add tags to a model version."""
        for key, value in tags.items():
            self.client.set_model_version_tag(
                name=self.model_name, version=str(version), key=key, value=str(value),
            )
        logger.info(f"✅ Added {len(tags)} tags to v{version}")


def register_model(
    model_uri: str,
    model_name: str = "fraud_detection_model",
    tags: Optional[Dict[str, str]] = None,
    description: Optional[str] = None,
) -> Dict[str, Any]:
    """Quick registration."""
    return ModelRegistry(model_name).register(model_uri, tags, description)


def load_registered_model(
    model_name: str = "fraud_detection_model",
    version: Optional[int] = None,
    stage: Optional[str] = None,
):
    """Load a registered model."""
    if version is not None:
        uri = f"models:/{model_name}/{version}"
    elif stage:
        uri = f"models:/{model_name}/{stage}"
    else:
        uri = f"models:/{model_name}/latest"

    logger.info(f"📥 Loading: {uri}")
    model = mlflow.pyfunc.load_model(uri)
    logger.info(f"✅ Loaded")
    return model


def promote_model(
    version: int,
    model_name: str = "fraud_detection_model",
    stage: str = ModelStage.PRODUCTION,
) -> None:
    """Quick promotion."""
    ModelRegistry(model_name).promote(version, stage)


def get_production_model(model_name: str = "fraud_detection_model"):
    """Load current production model."""
    return load_registered_model(model_name, stage=ModelStage.PRODUCTION)


def list_all_registered_models() -> List[str]:
    """List all registered models."""
    client = MlflowClient()
    try:
        models = client.search_registered_models()
        return [m.name for m in models]
    except MlflowException as e:
        logger.error(f"❌ {e}")
        return []


if __name__ == "__main__":
    print("🧪 Testing Model Registry\n")

    try:
        from ml_pipeline.registry.mlflow_config import setup_mlflow
        setup_mlflow()

        # List models
        models = list_all_registered_models()
        print(f"📦 Registered models: {len(models)}")
        for m in models:
            print(f"   • {m}")

        # Check registry
        registry = ModelRegistry("fraud_detection_model")
        versions = registry.get_all_versions()
        print(f"\n📦 Versions: {len(versions)}")
        for v in versions:
            print(f"   v{v['version']} → {v['stage']}")

        latest = registry.get_latest_version()
        if latest:
            print(f"\n🏆 Latest: v{latest['version']} ({latest['stage']})")
        else:
            print("\n⚠️ No versions registered yet")
            print("   Run: python scripts/register_best_model.py")

    except Exception as e:
        print(f"❌ {e}")
        print("Install MLflow: pip install mlflow")
