"""Core prediction service."""

import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from loguru import logger

from backend.core.exception_handler import PredictionException
from backend.schemas.prediction_schema import BatchTransactionRequest, PredictionResponse, TransactionRequest
from backend.services.fraud_risk_service import FraudRiskService
from backend.services.model_loader import model_loader
from backend.services.validation_service import ValidationService


class PredictionService:
    def __init__(self):
        self.risk_service = FraudRiskService()
        self.validator = ValidationService()

    def _align_features(self, df: pd.DataFrame) -> pd.DataFrame:
        expected = model_loader.feature_names
        if not expected: return df
        for col in expected:
            if col not in df.columns: df[col] = 0
        return df[expected]

    def _predict_probability(self, X: pd.DataFrame) -> float:
        model = model_loader.model
        try:
            if hasattr(model, "predict_proba"): return float(model.predict_proba(X)[0, 1])
            elif hasattr(model, "decision_function"):
                return float(1 / (1 + np.exp(-model.decision_function(X)[0])))
            return float(model.predict(X)[0])
        except Exception as e:
            raise PredictionException(f"Prediction failed: {e}")

    def predict_single(self, tx: TransactionRequest, include_explanation: bool = False) -> PredictionResponse:
        start = time.time()
        df = self.validator.transaction_to_dataframe(tx)
        df = self._align_features(df)

        probability = self._predict_probability(df)
        threshold = model_loader.optimal_threshold
        is_fraud = probability >= threshold

        risk_score = self.risk_service.calculate_risk_score(probability)
        risk_level = self.risk_service.get_risk_level(probability)
        recommendation = self.risk_service.get_recommendation(probability)

        latency_ms = (time.time() - start) * 1000

        logger.bind(prediction=True).info(f"prob={probability:.4f} fraud={is_fraud} {latency_ms:.2f}ms")

        return PredictionResponse(
            transaction_id=f"{tx.nameOrig}_{tx.step}",
            is_fraud=is_fraud, fraud_probability=round(probability, 4),
            risk_score=risk_score, risk_level=risk_level,
            threshold_used=threshold, model_version=model_loader.model_version,
            prediction_time_ms=round(latency_ms, 2),
            top_contributions=None, recommendation=recommendation,
        )

    def predict_batch(self, request: BatchTransactionRequest) -> Dict[str, Any]:
        start = time.time()
        predictions: List[PredictionResponse] = []
        for tx in request.transactions:
            try:
                pred = self.predict_single(tx, request.include_explanations)
                predictions.append(pred)
            except Exception as e:
                logger.error(f"Batch item failed: {e}")

        fraud_count = sum(1 for p in predictions if p.is_fraud)
        normal_count = len(predictions) - fraud_count
        avg_risk = sum(p.risk_score for p in predictions) / len(predictions) if predictions else 0

        return {
            "total_transactions": len(request.transactions),
            "fraud_count": fraud_count, "normal_count": normal_count,
            "fraud_percentage": round(fraud_count / len(predictions) * 100, 2) if predictions else 0,
            "average_risk_score": round(avg_risk, 2),
            "processing_time_ms": round((time.time() - start) * 1000, 2),
            "predictions": predictions,
        }
