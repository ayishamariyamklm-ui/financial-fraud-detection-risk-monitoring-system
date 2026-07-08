"""Batch prediction endpoint."""

from fastapi import APIRouter, Depends
from backend.api.dependencies import get_prediction_service
from backend.schemas.prediction_schema import (
    BatchPredictionResponse,
    BatchTransactionRequest,
)
from backend.services.prediction_service import PredictionService

router = APIRouter(prefix="/predict", tags=["Batch Prediction"])


@router.post("/batch", response_model=BatchPredictionResponse)
async def predict_batch(
    request: BatchTransactionRequest,
    service: PredictionService = Depends(get_prediction_service),
):
    return BatchPredictionResponse(**service.predict_batch(request))
