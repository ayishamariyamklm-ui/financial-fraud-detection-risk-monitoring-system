"""Balance-related feature engineering.

Balance changes, ratios, drain patterns, discrepancies.
"""

from typing import List

import numpy as np
import pandas as pd
from loguru import logger


class BalanceFeatures:
    """Creates balance-based features."""

    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self.feature_names: List[str] = []

    def create(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create all balance features."""
        logger.info("💵 Creating balance features...")
        df = df.copy()
        initial = df.shape[1]

        df = self._sender_features(df)
        df = self._receiver_features(df)
        df = self._discrepancy_features(df)
        df = self._balance_flags(df)

        logger.info(f"   ✅ {df.shape[1] - initial} balance features")
        return df

    def _sender_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if "oldbalanceOrg" not in df.columns or "newbalanceOrig" not in df.columns:
            return df

        df["balance_change_orig"] = df["newbalanceOrig"] - df["oldbalanceOrg"]
        df["balance_ratio_orig"] = df["newbalanceOrig"] / (df["oldbalanceOrg"] + 1)
        df["balance_drained_orig"] = (
            (df["oldbalanceOrg"] - df["newbalanceOrig"]) / (df["oldbalanceOrg"] + 1)
        ).clip(0, 1)
        df["abs_balance_change_orig"] = np.abs(df["balance_change_orig"])

        self.feature_names.extend([
            "balance_change_orig", "balance_ratio_orig",
            "balance_drained_orig", "abs_balance_change_orig",
        ])
        return df

    def _receiver_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if "oldbalanceDest" not in df.columns or "newbalanceDest" not in df.columns:
            return df

        df["balance_change_dest"] = df["newbalanceDest"] - df["oldbalanceDest"]
        df["balance_ratio_dest"] = df["newbalanceDest"] / (df["oldbalanceDest"] + 1)
        df["balance_increase_dest"] = (
            (df["newbalanceDest"] - df["oldbalanceDest"]) / (df["oldbalanceDest"] + 1)
        ).clip(-1, None)
        df["abs_balance_change_dest"] = np.abs(df["balance_change_dest"])

        self.feature_names.extend([
            "balance_change_dest", "balance_ratio_dest",
            "balance_increase_dest", "abs_balance_change_dest",
        ])
        return df

    def _discrepancy_features(self, df: pd.DataFrame) -> pd.DataFrame:
        required = ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
        if not all(c in df.columns for c in required):
            return df

        df["balance_diff_orig"] = df["oldbalanceOrg"] - df["newbalanceOrig"] - df["amount"]
        df["balance_diff_dest"] = df["newbalanceDest"] - df["oldbalanceDest"] - df["amount"]
        df["abs_balance_diff_orig"] = np.abs(df["balance_diff_orig"])
        df["abs_balance_diff_dest"] = np.abs(df["balance_diff_dest"])
        df["has_orig_discrepancy"] = (df["abs_balance_diff_orig"] > 0.01).astype(int)
        df["has_dest_discrepancy"] = (df["abs_balance_diff_dest"] > 0.01).astype(int)

        self.feature_names.extend([
            "balance_diff_orig", "balance_diff_dest",
            "abs_balance_diff_orig", "abs_balance_diff_dest",
            "has_orig_discrepancy", "has_dest_discrepancy",
        ])
        return df

    def _balance_flags(self, df: pd.DataFrame) -> pd.DataFrame:
        flags = []

        if "newbalanceOrig" in df.columns:
            df["sender_zero_after"] = (df["newbalanceOrig"] == 0).astype(int)
            flags.append("sender_zero_after")

        if "oldbalanceOrg" in df.columns:
            df["sender_had_balance"] = (df["oldbalanceOrg"] > 0).astype(int)
            df["sender_zero_before"] = (df["oldbalanceOrg"] == 0).astype(int)
            flags.extend(["sender_had_balance", "sender_zero_before"])

        if "oldbalanceDest" in df.columns:
            df["receiver_zero_before"] = (df["oldbalanceDest"] == 0).astype(int)
            df["receiver_had_balance"] = (df["oldbalanceDest"] > 0).astype(int)
            flags.extend(["receiver_zero_before", "receiver_had_balance"])

        if "newbalanceDest" in df.columns:
            df["receiver_zero_after"] = (df["newbalanceDest"] == 0).astype(int)
            flags.append("receiver_zero_after")

        if all(c in df.columns for c in ["oldbalanceOrg", "newbalanceOrig"]):
            df["complete_drainage"] = (
                (df["oldbalanceOrg"] > 0) & (df["newbalanceOrig"] == 0)
            ).astype(int)
            flags.append("complete_drainage")

        self.feature_names.extend(flags)
        return df

    def get_feature_names(self) -> List[str]:
        return self.feature_names.copy()


def create_balance_features(df: pd.DataFrame) -> pd.DataFrame:
    return BalanceFeatures().create(df)


def calculate_balance_drain(df: pd.DataFrame) -> pd.Series:
    if not all(c in df.columns for c in ["oldbalanceOrg", "newbalanceOrig"]):
        return pd.Series([0] * len(df))
    return ((df["oldbalanceOrg"] - df["newbalanceOrig"]) / (df["oldbalanceOrg"] + 1)).clip(0, 1)


def calculate_balance_ratios(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "oldbalanceOrg" in df.columns and "newbalanceOrig" in df.columns:
        df["balance_ratio_orig"] = df["newbalanceOrig"] / (df["oldbalanceOrg"] + 1)
    if "oldbalanceDest" in df.columns and "newbalanceDest" in df.columns:
        df["balance_ratio_dest"] = df["newbalanceDest"] / (df["oldbalanceDest"] + 1)
    return df


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from data.data_loader import load_raw_data

    print("🧪 Testing Balance Features\n")
    df = load_raw_data(nrows=1000)
    eng = BalanceFeatures()
    result = eng.create(df)
    print(f"Original: {df.shape[1]} | Final: {result.shape[1]} | New: {result.shape[1]-df.shape[1]}")
    for f in eng.get_feature_names():
        print(f"   • {f}")
