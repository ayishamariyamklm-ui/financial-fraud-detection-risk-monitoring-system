"""Structured logging service."""

import json
from datetime import datetime
from loguru import logger


class LoggingService:
    @staticmethod
    def log_prediction(
        tx_id: str, prob: float, is_fraud: bool, risk: str, latency: float
    ) -> None:
        logger.bind(prediction=True).info(
            json.dumps(
                {
                    "event": "prediction",
                    "tx_id": tx_id,
                    "prob": prob,
                    "fraud": is_fraud,
                    "risk": risk,
                    "latency_ms": latency,
                }
            )
        )

    @staticmethod
    def log_batch(total: int, fraud: int, time_ms: float) -> None:
        logger.bind(prediction=True).info(
            json.dumps(
                {"event": "batch", "total": total, "fraud": fraud, "time_ms": time_ms}
            )
        )

    @staticmethod
    def log_error(error_type: str, message: str) -> None:
        logger.error(
            json.dumps({"event": "error", "type": error_type, "message": message})
        )
