"""Batch fraud prediction module."""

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

VALID_TX_TYPES = {"CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"}


class BatchPredictor:
    """Batch fraud predictor."""

    def __init__(
        self,
        model_path: Optional[Path] = None,
        metadata_path: Optional[Path] = None,
        threshold_path: Optional[Path] = None,
        batch_size: int = 1000,
        auto_load: bool = True,
    ):
        self.model_path = model_path or DEFAULT_MODEL_PATH
        self.metadata_path = metadata_path or DEFAULT_METADATA_PATH
        self.threshold_path = threshold_path or DEFAULT_THRESHOLD_PATH
        self.batch_size = batch_size

        self.model = None
        self.metadata: Dict = {}
        self.threshold_config: Dict = {}
        self.feature_names: List[str] = []

        if auto_load:
            self.load()

    def load(self) -> None:
        """Load model and metadata."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"❌ Model not found: {self.model_path}")

        self.model = joblib.load(self.model_path)
        logger.info(f"✅ Model: {type(self.model).__name__}")

        if self.metadata_path.exists():
            with open(self.metadata_path, "r") as f:
                self.metadata = json.load(f)
            self.feature_names = self.metadata.get("features", [])

        if self.threshold_path.exists():
            with open(self.threshold_path, "r") as f:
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

    def preprocess_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Preprocess DataFrame for prediction."""
        df = df.copy()

        if "type" in df.columns:
            for tx_type in VALID_TX_TYPES:
                df[f"type_{tx_type}"] = (df["type"] == tx_type).astype(int)
            df = df.drop(columns=["type"])

        drop_cols = ["nameOrig", "nameDest", "isFraud", "isFlaggedFraud"]
        df = df.drop(columns=[c for c in drop_cols if c in df.columns])

        df = self._add_features(df)
        df = self._align_features(df)
        return df

    def _add_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if "balance_change_orig" in self.feature_names and "newbalanceOrig" in df.columns:
            df["balance_change_orig"] = df["newbalanceOrig"] - df["oldbalanceOrg"]
        if "balance_ratio_orig" in self.feature_names and "newbalanceOrig" in df.columns:
            df["balance_ratio_orig"] = df["newbalanceOrig"] / (df["oldbalanceOrg"] + 1)
        if "balance_drained_orig" in self.feature_names and "newbalanceOrig" in df.columns:
            df["balance_drained_orig"] = (df["oldbalanceOrg"] - df["newbalanceOrig"]) / (df["oldbalanceOrg"] + 1)
        if "sender_zero_after" in self.feature_names and "newbalanceOrig" in df.columns:
            df["sender_zero_after"] = (df["newbalanceOrig"] == 0).astype(int)
        if "amount_to_balance_ratio" in self.feature_names and "amount" in df.columns:
            df["amount_to_balance_ratio"] = df["amount"] / (df["oldbalanceOrg"] + 1)
        if "log_amount" in self.feature_names and "amount" in df.columns:
            df["log_amount"] = np.log1p(df["amount"])
        if "hour_of_day" in self.feature_names and "step" in df.columns:
            df["hour_of_day"] = df["step"] % 24
        if "is_night" in self.feature_names and "step" in df.columns:
            df["is_night"] = ((df["step"] % 24 < 6) | (df["step"] % 24 > 22)).astype(int)
        return df

    def _align_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.feature_names:
            return df
        for col in self.feature_names:
            if col not in df.columns:
                df[col] = 0
        return df[self.feature_names]

    def predict(
        self, df: pd.DataFrame,
        include_input: bool = True,
        include_risk: bool = True,
        show_progress: bool = True,
        custom_threshold: Optional[float] = None,
    ) -> pd.DataFrame:
        """Predict fraud for batch."""
        if self.model is None:
            raise RuntimeError("❌ Model not loaded")

        total = len(df)
        threshold = custom_threshold or self.optimal_threshold

        if show_progress:
            logger.info(f"🔮 Predicting {total:,} transactions...")

        start = time.time()
        original = df.copy()
        X = self.preprocess_dataframe(df)

        # Get probabilities
        predict_proba_fn = getattr(self.model, "predict_proba", None)
        if callable(predict_proba_fn):
            proba = predict_proba_fn(X)
            if proba is None:
                raise RuntimeError("❌ Model predict_proba returned None")
            proba = np.asarray(proba, dtype=float)
            if proba.ndim == 1:
                probs = proba
            elif proba.shape[1] >= 2:
                probs = proba[:, 1]
            else:
                probs = proba.ravel()
        else:
            decision_fn = getattr(self.model, "decision_function", None)
            if callable(decision_fn):
                scores = decision_fn(X)
                probs = 1 / (1 + np.exp(-np.asarray(scores, dtype=float)))
            else:
                probs = np.asarray(self.model.predict(X), dtype=float)

        preds = (probs >= threshold).astype(int)

        # Build results
        result = original if include_input else df.copy()
        result["fraud_probability"] = np.round(probs, 4)
        result["is_fraud"] = preds.astype(bool)
        result["threshold_used"] = threshold

        if include_risk:
            result["risk_score"] = np.round(probs * 100, 2)
            result["risk_level"] = pd.cut(
                probs, bins=[-0.001, 0.3, 0.5, 0.7, 1.01],
                labels=["LOW", "MEDIUM", "HIGH", "CRITICAL"],
            ).astype(str)

            action_map = {"LOW": "APPROVE", "MEDIUM": "REVIEW", "HIGH": "HOLD", "CRITICAL": "BLOCK"}
            result["recommended_action"] = result["risk_level"].map(action_map)

        result["model_name"] = self.model_name
        result["model_version"] = self.model_version

        latency = (time.time() - start) * 1000
        fraud_count = int(preds.sum())

        if show_progress:
            logger.info(f"✅ Done in {latency:.2f}ms ({latency/total:.3f}ms/tx)")
            logger.info(f"🚨 Fraud: {fraud_count:,} ({fraud_count/total*100:.2f}%)")

        return result

    def get_summary(self, results: pd.DataFrame) -> Dict[str, Any]:
        """Get summary statistics."""
        total = len(results)
        fraud = int(results["is_fraud"].sum())

        summary = {
            "total_transactions": total,
            "fraud_count": fraud,
            "normal_count": total - fraud,
            "fraud_percentage": round(fraud / total * 100, 4) if total > 0 else 0,
            "avg_probability": round(float(results["fraud_probability"].mean()), 4),
            "max_probability": round(float(results["fraud_probability"].max()), 4),
        }

        if "risk_level" in results.columns:
            summary["risk_distribution"] = {
                k: int(v) for k, v in results["risk_level"].value_counts().to_dict().items()
            }

        if "amount" in results.columns:
            summary["total_amount"] = round(float(results["amount"].sum()), 2)
            summary["fraud_amount"] = round(float(results.loc[results["is_fraud"], "amount"].sum()), 2)

        return summary

    def save_results(
        self, results: pd.DataFrame,
        output_path: Optional[Union[str, Path]] = None,
        format: str = "csv",
    ) -> Path:
        """Save results to file."""
        if output_path is None:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            output_path = PROJECT_ROOT / "reports" / f"batch_predictions_{timestamp}.{format}"

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if format == "csv":
            results.to_csv(output_path, index=False)
        elif format == "json":
            results.to_json(output_path, orient="records", indent=2)

        logger.info(f"✅ Saved: {output_path}")
        return output_path


_batch_predictor: Optional[BatchPredictor] = None


def get_batch_predictor() -> BatchPredictor:
    global _batch_predictor
    if _batch_predictor is None:
        _batch_predictor = BatchPredictor()
    return _batch_predictor


def predict_batch(transactions: List[Dict[str, Any]], include_risk: bool = True) -> pd.DataFrame:
    df = pd.DataFrame(transactions)
    return get_batch_predictor().predict(df, include_risk=include_risk)


def predict_from_dataframe(df: pd.DataFrame, include_risk: bool = True, include_input: bool = True) -> pd.DataFrame:
    return get_batch_predictor().predict(df, include_risk=include_risk, include_input=include_input)


def predict_from_csv(
    csv_path: Union[str, Path],
    output_path: Optional[Union[str, Path]] = None,
    include_risk: bool = True,
) -> pd.DataFrame:
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"❌ Not found: {csv_path}")

    df = pd.read_csv(csv_path)
    predictor = get_batch_predictor()
    results = predictor.predict(df, include_risk=include_risk)

    if output_path:
        predictor.save_results(results, output_path)

    return results


if __name__ == "__main__":
    print("🧪 Testing Batch Predictor\n")

    samples = [
        {"step": 1, "type": "TRANSFER", "amount": 181.00,
         "nameOrig": "C1", "oldbalanceOrg": 181.00, "newbalanceOrig": 0.00,
         "nameDest": "C2", "oldbalanceDest": 0.00, "newbalanceDest": 0.00},
        {"step": 100, "type": "PAYMENT", "amount": 50.50,
         "nameOrig": "C3", "oldbalanceOrg": 5000.00, "newbalanceOrig": 4949.50,
         "nameDest": "M1", "oldbalanceDest": 0.00, "newbalanceDest": 0.00},
    ]

    try:
        results = predict_batch(samples)
        print(results.to_string(index=False))
        summary = get_batch_predictor().get_summary(results)
        print(f"\nSummary: {summary}")
    except FileNotFoundError as e:
        print(f"❌ {e}")
        print("Run: python scripts/train_all_models.py")
