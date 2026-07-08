"""Main feature engineering orchestrator.

Combines all feature modules:
- Transaction features
- Balance features
- Customer behavior features
- Interaction features
"""

import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from loguru import logger


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "ml-pipeline"))


class FeatureEngineer:
    """Main feature engineering pipeline."""

    def __init__(
        self,
        include_transaction: bool = True,
        include_balance: bool = True,
        include_customer_behavior: bool = True,
        include_interactions: bool = True,
        verbose: bool = False,
    ):
        self.include_transaction = include_transaction
        self.include_balance = include_balance
        self.include_customer_behavior = include_customer_behavior
        self.include_interactions = include_interactions
        self.verbose = verbose
        self.all_features: List[str] = []
        self.stats: Dict = {}

    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create all features."""
        logger.info("=" * 60)
        logger.info("🔧 FEATURE ENGINEERING PIPELINE")
        logger.info("=" * 60)
        logger.info(f"   Input: {df.shape}")

        df = df.copy()
        initial_cols = df.shape[1]

        from features.transaction_features import TransactionFeatures
        from features.balance_features import BalanceFeatures
        from features.customer_behavior_features import CustomerBehaviorFeatures

        if self.include_transaction:
            eng = TransactionFeatures(verbose=self.verbose)
            df = eng.create(df)
            self.all_features.extend(eng.get_feature_names())

        if self.include_balance:
            eng = BalanceFeatures(verbose=self.verbose)
            df = eng.create(df)
            self.all_features.extend(eng.get_feature_names())

        if self.include_customer_behavior:
            eng = CustomerBehaviorFeatures(verbose=self.verbose)
            df = eng.create(df)
            self.all_features.extend(eng.get_feature_names())

        if self.include_interactions:
            df = self._create_interactions(df)

        df = self._encode_remaining(df)
        df = self.finalize(df)

        self.stats = {
            "original_columns": initial_cols,
            "final_columns": df.shape[1],
            "new_features": df.shape[1] - initial_cols,
            "total_rows": len(df),
        }

        logger.info("=" * 60)
        logger.info("✅ COMPLETE!")
        logger.info(f"   Original: {initial_cols} | Final: {df.shape[1]} | New: {df.shape[1]-initial_cols}")
        logger.info("=" * 60)

        return df

    def _create_interactions(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create interaction features."""
        logger.info("🔗 Creating interactions...")
        features = []

        if "type_TRANSFER" in df.columns and "amount" in df.columns:
            df["transfer_amount"] = df["amount"] * df["type_TRANSFER"]
            features.append("transfer_amount")

        if "type_CASH_OUT" in df.columns and "amount" in df.columns:
            df["cashout_amount"] = df["amount"] * df["type_CASH_OUT"]
            features.append("cashout_amount")

        if "type_PAYMENT" in df.columns and "amount" in df.columns:
            df["payment_amount"] = df["amount"] * df["type_PAYMENT"]
            features.append("payment_amount")

        if "type_TRANSFER" in df.columns and "amount" in df.columns:
            df["high_amount_transfer"] = (
                (df["amount"] > 100000) & (df["type_TRANSFER"] == 1)
            ).astype(int)
            features.append("high_amount_transfer")

        if "sender_zero_after" in df.columns and "type_TRANSFER" in df.columns:
            df["drained_transfer"] = (
                (df["sender_zero_after"] == 1) & (df["type_TRANSFER"] == 1)
            ).astype(int)
            features.append("drained_transfer")

        if "type_CASH_OUT" in df.columns and "amount" in df.columns:
            df["large_cashout"] = (
                (df["amount"] > 50000) & (df["type_CASH_OUT"] == 1)
            ).astype(int)
            features.append("large_cashout")

        if "sender_velocity" in df.columns and "amount" in df.columns:
            df["velocity_amount"] = df["sender_velocity"] * df["amount"]
            features.append("velocity_amount")

        if "balance_drained_orig" in df.columns and "type_TRANSFER" in df.columns:
            df["transfer_drain"] = df["balance_drained_orig"] * df["type_TRANSFER"]
            features.append("transfer_drain")

        if "amount_to_balance_ratio" in df.columns and "type_CASH_OUT" in df.columns:
            df["cashout_ratio"] = df["amount_to_balance_ratio"] * df["type_CASH_OUT"]
            features.append("cashout_ratio")

        self.all_features.extend(features)
        logger.info(f"   ✅ {len(features)} interaction features")
        return df

    def _encode_remaining(self, df: pd.DataFrame) -> pd.DataFrame:
        """Encode remaining categoricals."""
        if "amount_category" in df.columns:
            logger.info("🏷️  Encoding amount_category...")
            df = pd.get_dummies(df, columns=["amount_category"], prefix="amount_cat", drop_first=False)
            for col in df.select_dtypes("bool").columns:
                df[col] = df[col].astype(int)
            cat_cols = [c for c in df.columns if c.startswith("amount_cat_")]
            self.all_features.extend(cat_cols)
        return df

    def finalize(self, df: pd.DataFrame) -> pd.DataFrame:
        """Finalize: drop identifiers, handle inf/nan."""
        logger.info("🎯 Finalizing...")
        drop_cols = ["nameOrig", "nameDest", "isFlaggedFraud"]
        df = df.drop(columns=[c for c in drop_cols if c in df.columns])

        inf_count = np.isinf(df.select_dtypes(include=[np.number])).sum().sum()
        if inf_count > 0:
            df = df.replace([np.inf, -np.inf], 0)

        na_count = df.isnull().sum().sum()
        if na_count > 0:
            df = df.fillna(0)

        for col in df.select_dtypes("bool").columns:
            df[col] = df[col].astype(int)

        return df

    def get_feature_names(self) -> List[str]:
        return list(set(self.all_features))

    def get_stats(self) -> Dict:
        return self.stats.copy()


def create_all_features(df: pd.DataFrame, verbose: bool = False) -> pd.DataFrame:
    return FeatureEngineer(verbose=verbose).create_features(df)


def finalize_features(df: pd.DataFrame) -> pd.DataFrame:
    return FeatureEngineer().finalize(df)


if __name__ == "__main__":
    print("🧪 Testing Feature Engineering\n")
    sys.path.insert(0, str(PROJECT_ROOT / "ml-pipeline"))
    from data.data_loader import load_raw_data

    df = load_raw_data(nrows=5000)
    eng = FeatureEngineer(verbose=True)
    result = eng.create_features(df)

    stats = eng.get_stats()
    for k, v in stats.items():
        print(f"   {k}: {v}")
