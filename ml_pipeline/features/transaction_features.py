"""Transaction-related feature engineering.

Amount features, type encoding, time features, merchant flag.
"""

from typing import List

import numpy as np
import pandas as pd
from loguru import logger


VALID_TX_TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]


class TransactionFeatures:
    """Creates transaction-based features."""

    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self.feature_names: List[str] = []

    def create(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create all transaction features."""
        logger.info("🏷️  Creating transaction features...")
        df = df.copy()
        initial = df.shape[1]

        df = self._amount_features(df)
        df = self._encode_type(df)
        df = self._time_features(df)
        df = self._merchant_features(df)

        logger.info(f"   ✅ {df.shape[1] - initial} transaction features")
        return df

    def _amount_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if "amount" not in df.columns:
            return df

        df["log_amount"] = np.log1p(df["amount"])
        df["amount_percentile"] = df["amount"].rank(pct=True)
        df["amount_category"] = pd.cut(
            df["amount"],
            bins=[0, 1000, 10000, 100000, 1000000, float("inf")],
            labels=["micro", "small", "medium", "large", "huge"],
            include_lowest=True,
        )
        df["is_micro_amount"] = (df["amount"] < 1).astype(int)
        df["is_large_amount"] = (df["amount"] > 100000).astype(int)
        df["is_huge_amount"] = (df["amount"] > 1000000).astype(int)

        if "oldbalanceOrg" in df.columns:
            df["amount_to_balance_ratio"] = df["amount"] / (df["oldbalanceOrg"] + 1)
            df["amount_over_balance"] = (df["amount"] > df["oldbalanceOrg"]).astype(int)
            df["amount_equal_balance"] = (df["amount"] == df["oldbalanceOrg"]).astype(int)

        self.feature_names.extend([
            "log_amount", "amount_percentile", "amount_category",
            "is_micro_amount", "is_large_amount", "is_huge_amount",
        ])
        if "oldbalanceOrg" in df.columns:
            self.feature_names.extend(["amount_to_balance_ratio", "amount_over_balance", "amount_equal_balance"])

        return df

    def _encode_type(self, df: pd.DataFrame) -> pd.DataFrame:
        if "type" not in df.columns:
            return df

        df = pd.get_dummies(df, columns=["type"], prefix="type", drop_first=False)

        for t in VALID_TX_TYPES:
            col = f"type_{t}"
            if col not in df.columns:
                df[col] = 0

        type_cols = [f"type_{t}" for t in VALID_TX_TYPES]
        for col in type_cols:
            if col in df.columns:
                df[col] = df[col].astype(int)

        self.feature_names.extend(type_cols)
        return df

    def _time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if "step" not in df.columns:
            return df

        df["hour_of_day"] = df["step"] % 24
        df["day_of_month"] = df["step"] // 24
        df["week_of_month"] = df["day_of_month"] // 7
        df["hour_sin"] = np.sin(2 * np.pi * df["hour_of_day"] / 24)
        df["hour_cos"] = np.cos(2 * np.pi * df["hour_of_day"] / 24)
        df["is_business_hours"] = ((df["hour_of_day"] >= 9) & (df["hour_of_day"] <= 17)).astype(int)
        df["is_night"] = ((df["hour_of_day"] < 6) | (df["hour_of_day"] > 22)).astype(int)
        df["is_morning"] = ((df["hour_of_day"] >= 6) & (df["hour_of_day"] < 12)).astype(int)
        df["is_afternoon"] = ((df["hour_of_day"] >= 12) & (df["hour_of_day"] < 18)).astype(int)
        df["is_evening"] = ((df["hour_of_day"] >= 18) & (df["hour_of_day"] <= 22)).astype(int)
        df["is_weekend"] = (df["day_of_month"] % 7 >= 5).astype(int)

        self.feature_names.extend([
            "hour_of_day", "day_of_month", "week_of_month",
            "hour_sin", "hour_cos", "is_business_hours", "is_night",
            "is_morning", "is_afternoon", "is_evening", "is_weekend",
        ])
        return df

    def _merchant_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if "nameDest" not in df.columns:
            return df

        df["is_merchant"] = df["nameDest"].str.startswith("M").astype(int)
        self.feature_names.append("is_merchant")

        if "nameOrig" in df.columns:
            df["is_customer_to_customer"] = (
                df["nameOrig"].str.startswith("C") & df["nameDest"].str.startswith("C")
            ).astype(int)
            self.feature_names.append("is_customer_to_customer")

        return df

    def get_feature_names(self) -> List[str]:
        return self.feature_names.copy()


def create_transaction_features(df: pd.DataFrame) -> pd.DataFrame:
    return TransactionFeatures().create(df)


def encode_transaction_type(df: pd.DataFrame) -> pd.DataFrame:
    return TransactionFeatures()._encode_type(df)


def create_time_features(df: pd.DataFrame) -> pd.DataFrame:
    return TransactionFeatures()._time_features(df)


if __name__ == "__main__":
    import sys
    from pathlib import Path
    import importlib

    root_dir = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root_dir))
    load_raw_data = importlib.import_module("ml_pipeline.data.data_loader").load_raw_data

    print("🧪 Testing Transaction Features\n")
    df = load_raw_data(nrows=1000)
    eng = TransactionFeatures()
    result = eng.create(df)
    print(f"Original: {df.shape[1]} | Final: {result.shape[1]} | New: {result.shape[1]-df.shape[1]}")
    for f in eng.get_feature_names():
        print(f"   • {f}")
