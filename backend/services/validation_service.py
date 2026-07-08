"""Input validation service."""

from typing import Dict
import pandas as pd
from backend.core.exception_handler import InvalidTransactionException
from backend.schemas.prediction_schema import TransactionRequest

VALID_TYPES = {"CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"}


class ValidationService:
    @staticmethod
    def validate_transaction(tx: TransactionRequest) -> Dict:
        data = tx.model_dump()
        if data["type"] not in VALID_TYPES:
            raise InvalidTransactionException(f"Invalid type: {data['type']}")
        if data["amount"] < 0:
            raise InvalidTransactionException("Negative amount")
        return data

    @staticmethod
    def transaction_to_dataframe(tx: TransactionRequest) -> pd.DataFrame:
        data = ValidationService.validate_transaction(tx)
        df = pd.DataFrame([data])
        for t in VALID_TYPES:
            df[f"type_{t}"] = (df["type"] == t).astype(int)
        df = df.drop(columns=["type", "nameOrig", "nameDest"], errors="ignore")
        return df
