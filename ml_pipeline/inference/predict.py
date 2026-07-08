"""Single transaction fraud prediction module."""

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import joblib
import numpy as np
import pandas as pd
from loguru import logger


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "ml-pipeline"))

DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "fraud_detection_model.pkl"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"
DEFAULT_THRESHOLD_PATH = PROJECT_ROOT / "models" / "threshold_config.json"
DEFAULT_PREPROCESSOR_PATH = PROJECT_ROOT / "models" / "preprocessor.pkl"

VALID_TX_TYPES = {"CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"}


class FraudPredictor:
    """Single transaction fraud predictor."""

    def __init__(
        self,
        model_path: Optional[Path] = None,
        metadata_path: Optional[Path] = None,
        threshold_path: Optional[Path] = None,
        preprocessor_path: Optional[Path] = None,
        auto_load: bool = True,
    ):
        self.model_path = model_path or DEFAULT_MODEL_PATH
        self.metadata_path = metadata_path or DEFAULT_METADATA_PATH
        self.threshold_path = threshold_path or DEFAULT_THRESHOLD_PATH
        self.preprocessor_path = preprocessor_path or DEFAULT_PREPROCESSOR_PATH

        self.model = None
        self.preprocessor = None
        self.metadata: Dict = {}
        self.threshold_config: Dict = {}
        self.feature_names: List[str] = []

        if auto_load:
            self.load()

    def load(self) -> None:
        """Load model and related artifacts."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"❌ Model not found: {self.model_path}")

        self.model = joblib.load(self.model_path)
        logger.info(f"✅ Model: {type(self.model).__name__}")

        if self.preprocessor_path.exists():
            try:
                self.preprocessor = joblib.load(self.preprocessor_path)
            except Exception:
                pass

        if self.metadata_path.exists():
            with open(self.metadata_path, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)
            self.feature_names = self.metadata.get("features", [])

        if self.threshold_path.exists():
            with open(self.threshold_path, "r", encoding="utf-8") as f:
                self.threshold_config = json.load(f)

    @property
    def optimal_threshold(self) -> float:
        return self.threshold_config.get("optimal_threshold", 0.5)

    @property
    def model_version(self) -> str:
        return self.metadata.get("version", "1.0.0")

    @property
    def model_name(self) -> str:
        return self.metadata.get("model_name", type(self.model).__name__)

    @staticmethod
    def validate_transaction(transaction: Dict[str, Any]) -> Dict[str, Any]:
        """Validate transaction dictionary."""
        required = ["step", "type", "amount", "nameOrig", "oldbalanceOrg",
                     "newbalanceOrig", "nameDest", "oldbalanceDest", "newbalanceDest"]

        missing = [f for f in required if f not in transaction]
        if missing:
            raise ValueError(f"❌ Missing fields: {missing}")

        if transaction["type"] not in VALID_TX_TYPES:
            raise ValueError(f"❌ Invalid type: {transaction['type']}")

        if transaction["amount"] < 0:
            raise ValueError("❌ Negative amount")

        for field in ["step", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]:
            transaction[field] = float(transaction[field])

        return transaction

    def preprocess(self, transaction: Dict[str, Any]) -> pd.DataFrame:
        """Convert transaction dict to model-ready DataFrame."""
        transaction = self.validate_transaction(transaction)
        df = pd.DataFrame([transaction])

        for tx_type in VALID_TX_TYPES:
            df[f"type_{tx_type}"] = (df["type"] == tx_type).astype(int)

        df = df.drop(columns=["type", "nameOrig", "nameDest"], errors="ignore")
        df = self._add_features(df)
        df = self._align_features(df)

        return df

    def _add_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add engineered features matching training."""
        if "balance_change_orig" in self.feature_names:
            df["balance_change_orig"] = df["newbalanceOrig"] - df["oldbalanceOrg"]
        if "balance_ratio_orig" in self.feature_names:
            df["balance_ratio_orig"] = df["newbalanceOrig"] / (df["oldbalanceOrg"] + 1)
        if "balance_drained_orig" in self.feature_names:
            df["balance_drained_orig"] = (df["oldbalanceOrg"] - df["newbalanceOrig"]) / (df["oldbalanceOrg"] + 1)
        if "sender_zero_after" in self.feature_names:
            df["sender_zero_after"] = (df["newbalanceOrig"] == 0).astype(int)
        if "amount_to_balance_ratio" in self.feature_names:
            df["amount_to_balance_ratio"] = df["amount"] / (df["oldbalanceOrg"] + 1)
        if "log_amount" in self.feature_names:
            df["log_amount"] = np.log1p(df["amount"])
        if "hour_of_day" in self.feature_names:
            df["hour_of_day"] = df["step"] % 24
        if "is_night" in self.feature_names:
            df["is_night"] = ((df["step"] % 24 < 6) | (df["step"] % 24 > 22)).astype(int)
        return df

    def _align_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Align columns to model's expected features."""
        if not self.feature_names:
            return df
        for col in self.feature_names:
            if col not in df.columns:
                df[col] = 0
        return df[self.feature_names]

    def predict(
        self, transaction: Dict[str, Any],
        return_details: bool = True,
        custom_threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Predict fraud for a single transaction."""
        if self.model is None:
            raise RuntimeError("❌ Model not loaded")

        start = time.time()
        X = self.preprocess(transaction)
        probability = self._get_probability(X)
        threshold = custom_threshold or self.optimal_threshold
        is_fraud = probability >= threshold

        risk_score = round(probability * 100, 2)

        if probability >= 0.9:
            risk_level = "CRITICAL"
        elif probability >= 0.7:
            risk_level = "HIGH"
        elif probability >= 0.5:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"

        recommendations = {
            "LOW": "✅ APPROVE",
            "MEDIUM": "⚠️ REVIEW",
            "HIGH": "🚨 HOLD",
            "CRITICAL": "🛑 BLOCK",
        }

        latency_ms = (time.time() - start) * 1000

        if return_details:
            return {
                "transaction_id": f"{transaction.get('nameOrig', 'unknown')}_{transaction.get('step', 0)}",
                "is_fraud": bool(is_fraud),
                "fraud_probability": round(float(probability), 4),
                "risk_score": risk_score,
                "risk_level": risk_level,
                "threshold_used": round(float(threshold), 4),
                "recommendation": recommendations.get(risk_level, "REVIEW"),
                "model_version": self.model_version,
                "prediction_time_ms": round(latency_ms, 2),
            }
        return {"is_fraud": bool(is_fraud), "probability": round(float(probability), 4)}

    def _get_probability(self, X: pd.DataFrame) -> float:
        if self.model is None:
            raise RuntimeError("❌ Model not loaded")

        if hasattr(self.model, "predict_proba"):
            return float(self.model.predict_proba(X)[0, 1])
        elif hasattr(self.model, "decision_function"):
            score = self.model.decision_function(X)[0]
            return float(1 / (1 + np.exp(-score)))
        return float(self.model.predict(X)[0])


_predictor: Optional[FraudPredictor] = None


def load_predictor(model_path: Optional[Path] = None, force: bool = False) -> FraudPredictor:
    global _predictor
    if _predictor is None or force:
        _predictor = FraudPredictor(model_path=model_path)
    return _predictor


def predict_single(transaction: Dict[str, Any], return_details: bool = True) -> Dict[str, Any]:
    return load_predictor().predict(transaction, return_details)


def predict_from_dict(transaction: Dict[str, Any]) -> Dict[str, Any]:
    return predict_single(transaction)


if __name__ == "__main__":
    print("🧪 Testing Fraud Predictor\n")

    samples = {
        "🚨 Suspicious Transfer": {
            "step": 1, "type": "TRANSFER", "amount": 181.00,
            "nameOrig": "C1231006815", "oldbalanceOrg": 181.00,
            "newbalanceOrig": 0.00, "nameDest": "C1666544295",
            "oldbalanceDest": 0.00, "newbalanceDest": 0.00,
        },
        "✅ Normal Payment": {
            "step": 100, "type": "PAYMENT", "amount": 50.50,
            "nameOrig": "C1000000001", "oldbalanceOrg": 5000.00,
            "newbalanceOrig": 4949.50, "nameDest": "M2000000001",
            "oldbalanceDest": 0.00, "newbalanceDest": 0.00,
        },
    }

    try:
        predictor = FraudPredictor()
        for label, tx in samples.items():
            result = predictor.predict(tx)
            print(f"\n{label}")
            print(f"   Fraud: {result['is_fraud']} | Prob: {result['fraud_probability']:.4f}")
            print(f"   Risk: {result['risk_level']} | Score: {result['risk_score']}")
            print(f"   {result['recommendation']} | {result['prediction_time_ms']:.2f}ms")
    except FileNotFoundError as e:
        print(f"❌ {e}")
        print("Run first: python scripts/train_all_models.py")
