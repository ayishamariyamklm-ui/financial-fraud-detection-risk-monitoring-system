"""Prediction schemas."""

from datetime import datetime
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class TransactionType(str, Enum):
    CASH_IN = "CASH_IN"
    CASH_OUT = "CASH_OUT"
    DEBIT = "DEBIT"
    PAYMENT = "PAYMENT"
    TRANSFER = "TRANSFER"


class RiskLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class TransactionRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "step": 1,
                "type": "TRANSFER",
                "amount": 181.00,
                "nameOrig": "C1231006815",
                "oldbalanceOrg": 181.00,
                "newbalanceOrig": 0.00,
                "nameDest": "C1666544295",
                "oldbalanceDest": 0.00,
                "newbalanceDest": 0.00,
            }
        }
    )
    step: int = Field(..., ge=0, le=744)
    type: TransactionType
    amount: float = Field(..., ge=0)
    nameOrig: str = Field(..., min_length=1)
    oldbalanceOrg: float = Field(..., ge=0)
    newbalanceOrig: float = Field(..., ge=0)
    nameDest: str = Field(..., min_length=1)
    oldbalanceDest: float = Field(..., ge=0)
    newbalanceDest: float = Field(..., ge=0)

    @field_validator("amount")
    @classmethod
    def validate_amount(cls, v):
        if v > 1_000_000_000:
            raise ValueError("Amount too large")
        return round(v, 2)


class BatchTransactionRequest(BaseModel):
    transactions: List[TransactionRequest] = Field(..., min_length=1, max_length=1000)
    include_explanations: bool = Field(default=False)


class FeatureContribution(BaseModel):
    feature: str
    value: float | int | str
    shap_value: float
    impact: str


class PredictionResponse(BaseModel):
    transaction_id: Optional[str] = None
    is_fraud: bool
    fraud_probability: float = Field(..., ge=0, le=1)
    risk_score: float = Field(..., ge=0, le=100)
    risk_level: RiskLevel
    threshold_used: float
    model_version: str
    prediction_time_ms: float
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    top_contributions: Optional[List[FeatureContribution]] = None
    recommendation: str


class BatchPredictionResponse(BaseModel):
    total_transactions: int
    fraud_count: int
    normal_count: int
    fraud_percentage: float
    average_risk_score: float
    processing_time_ms: float
    predictions: List[PredictionResponse]
    timestamp: datetime = Field(default_factory=datetime.utcnow)
