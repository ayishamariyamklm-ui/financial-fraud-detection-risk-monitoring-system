"""
Financial Fraud Detection - Register Best Model to MLflow

Files Updated (Per YOUR Structure):
    models/model_metadata.json (updated with MLflow info)
"""

import argparse
import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

import joblib
from loguru import logger

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

warnings.filterwarnings("ignore")

MODELS_DIR = PROJECT_ROOT / "models"
MODEL_FILE = MODELS_DIR / "fraud_detection_model.pkl"
METADATA_FILE = MODELS_DIR / "model_metadata.json"
PERFORMANCE_FILE = MODELS_DIR / "model_performance.json"
DEFAULT_MODEL_NAME = "fraud_detection_model"


def main() -> int:
    parser = argparse.ArgumentParser(description="Register best model to MLflow")
    parser.add_argument("--model-name", "-n", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--promote-to-production", action="store_true")
    parser.add_argument("--tracking-uri", type=str, default=None)
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    logger.remove()
    logger.add(sys.stdout, level="DEBUG" if args.verbose else "INFO",
               format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | <level>{message}</level>", colorize=True)

    print(f"\n{'='*70}\n📦 REGISTER BEST MODEL\n{'='*70}")

    # Check model exists
    if not MODEL_FILE.exists():
        print(f"❌ Model not found: {MODEL_FILE}\nRun: python scripts/train_all_models.py")
        return 1

    try:
        import mlflow
        import mlflow.sklearn
        from mlflow.models import infer_signature
    except ImportError:
        print("❌ MLflow not installed. pip install mlflow")
        return 1

    # Try several possible import paths for the project's mlflow config
    setup_mlflow = None
    possible_paths = [
        "src.ml_pipeline.registry.mlflow_config",
        "ml_pipeline.registry.mlflow_config",
        "registry.mlflow_config",
        "registry.mlflow_config.mlflow_config",
        "mlflow_config",
    ]
    for mod_name in possible_paths:
        try:
            module = __import__(mod_name, fromlist=["setup_mlflow"]) if "." in mod_name else __import__(mod_name)
            setup_mlflow = getattr(module, "setup_mlflow", None)
            if setup_mlflow:
                break
        except Exception:
            pass

    # As a fallback, try adding common project dirs to sys.path and re-attempt
    if setup_mlflow is None:
        for p in [PROJECT_ROOT / "ml-pipeline", PROJECT_ROOT / "src", PROJECT_ROOT]:
            sys.path.insert(0, str(p))
            for mod_name in possible_paths:
                try:
                    module = __import__(mod_name, fromlist=["setup_mlflow"]) if "." in mod_name else __import__(mod_name)
                    setup_mlflow = getattr(module, "setup_mlflow", None)
                    if setup_mlflow:
                        break
                except Exception:
                    pass
            if setup_mlflow:
                break

    if setup_mlflow is None:
        print("❌ MLflow config not found. Check ml-pipeline directory or PYTHONPATH")
        return 1

    # Setup MLflow
    setup_mlflow(tracking_uri=args.tracking_uri)

    # Load model
    model = joblib.load(MODEL_FILE)
    logger.info(f"✅ Model: {type(model).__name__}")

    # Load metadata
    metadata = {}
    if METADATA_FILE.exists():
        with open(METADATA_FILE) as f:
            metadata = json.load(f)

    # Load performance
    performance = {}
    if PERFORMANCE_FILE.exists():
        with open(PERFORMANCE_FILE) as f:
            performance = json.load(f)

    # Register
    try:
        with mlflow.start_run(run_name=f"register_{args.model_name}") as run:
            run_id = run.info.run_id
            logger.info(f"🚀 Run ID: {run_id}")

            # Log params
            if hasattr(model, "get_params"):
                params = model.get_params()
                for k, v in params.items():
                    if v is not None and isinstance(v, (int, float, str, bool)):
                        try:
                            mlflow.log_param(k, v)
                        except Exception:
                            pass

            # Log metrics
            if performance and "best_metrics" in performance:
                for k, v in performance["best_metrics"].items():
                    if isinstance(v, (int, float)):
                        mlflow.log_metric(k, v)

            # Log tags
            for key in ["model_name", "model_type", "version"]:
                if key in metadata:
                    mlflow.set_tag(key, str(metadata[key]))

            # Log model
            mlflow.sklearn.log_model(
                sk_model=model, artifact_path="model",
                registered_model_name=args.model_name,
            )
            logger.info(f"✅ Registered: {args.model_name}")

            # Get version
            client = mlflow.MlflowClient()
            versions = client.search_model_versions(f"name='{args.model_name}'")
            latest_version = max(int(v.version) for v in versions)

            # Promote to Staging
            client.transition_model_version_stage(
                name=args.model_name, version=str(latest_version), stage="Staging",
            )
            logger.info(f"✅ Promoted v{latest_version} → Staging")

            # Promote to Production
            if args.promote_to_production:
                for v in versions:
                    if v.current_stage == "Production" and int(v.version) != latest_version:
                        client.transition_model_version_stage(
                            name=args.model_name, version=str(v.version), stage="Archived",
                        )
                client.transition_model_version_stage(
                    name=args.model_name, version=str(latest_version), stage="Production",
                )
                logger.info(f"✅ Promoted v{latest_version} → Production")

            stage = "Production" if args.promote_to_production else "Staging"

        # Update metadata
        metadata["mlflow"] = {
            "registered": True, "registered_at": datetime.now().isoformat(),
            "model_name": args.model_name, "run_id": run_id,
            "version": latest_version, "stage": stage,
        }
        with open(METADATA_FILE, "w") as f:
            json.dump(metadata, f, indent=2, default=str)
        logger.info(f"✅ Updated: model_metadata.json")

        print(f"\n🏆 {args.model_name} v{latest_version} → {stage}")
        print(f"   Run ID: {run_id}")
        print(f"\n💡 View: mlflow ui --backend-store-uri file:./mlruns\n")

    except Exception as e:
        logger.error(f"❌ Registration failed: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
