"""Single prediction endpoint."""

from fastapi import APIRouter, Depends, Query
from backend.api.dependencies import get_prediction_service
from backend.schemas.prediction_schema import PredictionResponse, TransactionRequest
from backend.services.prediction_service import PredictionService

router = APIRouter(prefix="/predict", tags=["Prediction"])


@router.post("", response_model=PredictionResponse)
async def predict(
    tx: TransactionRequest,
    include_explanation: bool = Query(default=False),
    service: PredictionService = Depends(get_prediction_service),
):
    return service.predict_single(tx, include_explanation)
