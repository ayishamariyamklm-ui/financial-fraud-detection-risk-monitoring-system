"""Customer behavior feature engineering.

Transaction velocity, frequency, customer aggregates.
"""

from typing import List

import numpy as np
import pandas as pd
from loguru import logger


class CustomerBehaviorFeatures:
    """Creates customer behavior features."""

    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self.feature_names: List[str] = []

    def create(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create all customer behavior features."""
        logger.info("👥 Creating customer behavior features...")
        df = df.copy()
        initial = df.shape[1]

        df = self._sender_aggregates(df)
        df = self._receiver_aggregates(df)
        df = self._velocity_features(df)
        df = self._frequency_features(df)

        logger.info(f"   ✅ {df.shape[1] - initial} customer features")
        return df

    def _sender_aggregates(self, df: pd.DataFrame) -> pd.DataFrame:
        if "nameOrig" not in df.columns:
            return df

        logger.info("   📊 Sender aggregates...")

        # Transaction count per sender
        counts = df.groupby("nameOrig").size().rename("sender_total_transactions")
        df = df.merge(counts.reset_index(), on="nameOrig", how="left")

        if "amount" in df.columns:
            # Total amount per sender
            totals = df.groupby("nameOrig")["amount"].sum().rename("sender_total_amount")
            df = df.merge(totals.reset_index(), on="nameOrig", how="left")

            # Average amount
            avgs = df.groupby("nameOrig")["amount"].mean().rename("sender_avg_amount")
            df = df.merge(avgs.reset_index(), on="nameOrig", how="left")

            # Max amount
            maxs = df.groupby("nameOrig")["amount"].max().rename("sender_max_amount")
            df = df.merge(maxs.reset_index(), on="nameOrig", how="left")

        self.feature_names.extend([
            "sender_total_transactions", "sender_total_amount",
            "sender_avg_amount", "sender_max_amount",
        ])
        return df

    def _receiver_aggregates(self, df: pd.DataFrame) -> pd.DataFrame:
        if "nameDest" not in df.columns:
            return df

        logger.info("   📊 Receiver aggregates...")

        counts = df.groupby("nameDest").size().rename("receiver_total_transactions")
        df = df.merge(counts.reset_index(), on="nameDest", how="left")

        if "amount" in df.columns:
            totals = df.groupby("nameDest")["amount"].sum().rename("receiver_total_amount")
            df = df.merge(totals.reset_index(), on="nameDest", how="left")

            avgs = df.groupby("nameDest")["amount"].mean().rename("receiver_avg_amount")
            df = df.merge(avgs.reset_index(), on="nameDest", how="left")

        self.feature_names.extend([
            "receiver_total_transactions", "receiver_total_amount", "receiver_avg_amount",
        ])
        return df

    def _velocity_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if "nameOrig" not in df.columns or "step" not in df.columns:
            return df

        logger.info("   ⚡ Velocity features...")

        time_span = df.groupby("nameOrig")["step"].agg(
            lambda x: max(1, x.max() - x.min())
        ).rename("sender_time_span")
        df = df.merge(time_span.reset_index(), on="nameOrig", how="left")

        if "sender_total_transactions" in df.columns:
            df["sender_velocity"] = df["sender_total_transactions"] / df["sender_time_span"]

        if "sender_total_amount" in df.columns:
            df["sender_amount_velocity"] = df["sender_total_amount"] / df["sender_time_span"]

        self.feature_names.extend(["sender_time_span", "sender_velocity", "sender_amount_velocity"])
        return df

    def _frequency_features(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("   📊 Frequency features...")
        features = []

        if "sender_total_transactions" in df.columns:
            df["is_frequent_sender"] = (df["sender_total_transactions"] > 10).astype(int)
            df["is_new_sender"] = (df["sender_total_transactions"] == 1).astype(int)
            features.extend(["is_frequent_sender", "is_new_sender"])

        if "receiver_total_transactions" in df.columns:
            df["is_frequent_receiver"] = (df["receiver_total_transactions"] > 10).astype(int)
            df["is_new_receiver"] = (df["receiver_total_transactions"] == 1).astype(int)
            features.extend(["is_frequent_receiver", "is_new_receiver"])

        if "sender_total_amount" in df.columns:
            median = df["sender_total_amount"].median()
            df["is_high_value_sender"] = (df["sender_total_amount"] > median * 10).astype(int)
            features.append("is_high_value_sender")

        self.feature_names.extend(features)
        return df

    def get_feature_names(self) -> List[str]:
        return self.feature_names.copy()


def create_customer_features(df: pd.DataFrame) -> pd.DataFrame:
    return CustomerBehaviorFeatures().create(df)


def calculate_velocity_features(df: pd.DataFrame) -> pd.DataFrame:
    eng = CustomerBehaviorFeatures()
    df = eng._sender_aggregates(df)
    df = eng._velocity_features(df)
    return df


def calculate_frequency_features(df: pd.DataFrame) -> pd.DataFrame:
    eng = CustomerBehaviorFeatures()
    df = eng._sender_aggregates(df)
    df = eng._receiver_aggregates(df)
    df = eng._frequency_features(df)
    return df


if __name__ == "__main__":
    import sys
    import importlib.util
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo_root))

    data_loader_path = repo_root / "ml_pipeline" / "data" / "data_loader.py"
    if not data_loader_path.exists():
        data_loader_path = repo_root / "ml_pipeline" / "data" / "data_loader.py"

    if not data_loader_path.exists():
        raise ImportError(f"Could not locate data_loader.py under {repo_root}")

    spec = importlib.util.spec_from_file_location("data_loader", data_loader_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module from {data_loader_path}")
    data_loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(data_loader)

    load_raw_data = data_loader.load_raw_data

    print("🧪 Testing Customer Behavior Features\n")
    df = load_raw_data(nrows=5000)
    eng = CustomerBehaviorFeatures()
    result = eng.create(df)
    print(f"Original: {df.shape[1]} | Final: {result.shape[1]} | New: {result.shape[1]-df.shape[1]}")
    for f in eng.get_feature_names():
        print(f"   • {f}")
