"""Model info endpoints."""

from fastapi import APIRouter
from backend.schemas.monitoring_schema import ModelInfoResponse
from backend.services.model_loader import model_loader

router = APIRouter(prefix="/model", tags=["Model Info"])


@router.get("/info", response_model=ModelInfoResponse)
async def model_info():
    if not model_loader.is_loaded:
        model_loader.load()
    m = model_loader.metadata
    return ModelInfoResponse(
        model_name=m.get("model_name", "Unknown"),
        model_version=model_loader.model_version,
        model_type=m.get("model_type", "Unknown"),
        trained_at=m.get("trained_at"),
        feature_count=len(model_loader.feature_names),
        features=(
            model_loader.feature_names[:20] if model_loader.feature_names else None
        ),
        performance=model_loader.performance.get("best_metrics"),
        threshold=model_loader.optimal_threshold,
    )


@router.get("/performance")
async def performance():
    if not model_loader.is_loaded:
        model_loader.load()
    return model_loader.performance or {"message": "No data"}


@router.get("/threshold")
async def threshold():
    if not model_loader.is_loaded:
        model_loader.load()
    return model_loader.threshold_config or {"message": "No data"}
