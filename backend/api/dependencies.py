"""FastAPI dependencies."""

from fastapi import Depends
from backend.core.security import verify_api_key
from backend.services.model_loader import model_loader
from backend.services.prediction_service import PredictionService


def get_prediction_service() -> PredictionService:
    if not model_loader.is_loaded:
        model_loader.load()
    return PredictionService()


def get_current_api_key(api_key: str = Depends(verify_api_key)) -> str:
    return api_key
