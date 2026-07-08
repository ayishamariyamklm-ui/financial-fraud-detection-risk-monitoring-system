"""Data cleaning module for Financial Fraud Detection.

Handles duplicates, missing values, outliers, invalid values,
and balance inconsistencies.
"""

from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
from loguru import logger


class DataCleaner:
    """Comprehensive data cleaning."""

    VALID_TX_TYPES = {"CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"}

    def __init__(
        self,
        remove_duplicates: bool = True,
        handle_missing: str = "drop",
        outlier_method: str = "none",
        outlier_threshold: float = 3.0,
        fix_balance_inconsistencies: bool = True,
    ):
        self.remove_duplicates = remove_duplicates
        self.handle_missing = handle_missing
        self.outlier_method = outlier_method
        self.outlier_threshold = outlier_threshold
        self.fix_balance_inconsistencies = fix_balance_inconsistencies
        self.stats: Dict[str, Any] = {}

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run complete cleaning pipeline."""
        logger.info("🧹 Starting data cleaning...")
        logger.info(f"   Initial shape: {df.shape}")

        original_rows = len(df)
        df = df.copy()

        df = self._fix_data_types(df)
        df = self._handle_missing_values(df)

        if self.remove_duplicates:
            df = self._remove_duplicates(df)

        df = self._validate_transaction_types(df)
        df = self._fix_invalid_values(df)

        if self.outlier_method != "none":
            df = self._handle_outliers(df)

        if self.fix_balance_inconsistencies:
            df = self._check_balance_inconsistencies(df)

        self.stats["original_rows"] = original_rows
        self.stats["cleaned_rows"] = len(df)
        self.stats["removed_rows"] = original_rows - len(df)
        self.stats["removed_pct"] = round(
            (original_rows - len(df)) / original_rows * 100, 4
        )

        logger.info("=" * 60)
        logger.info("✅ Cleaning complete!")
        logger.info(f"   Original: {original_rows:,} | Cleaned: {len(df):,} | Removed: {self.stats['removed_rows']:,}")
        logger.info("=" * 60)

        return df

    def _fix_data_types(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("🔧 Fixing data types...")
        type_map = {
            "step": np.int64,
            "amount": np.float64,
            "oldbalanceOrg": np.float64,
            "newbalanceOrig": np.float64,
            "oldbalanceDest": np.float64,
            "newbalanceDest": np.float64,
            "isFraud": np.int64,
            "isFlaggedFraud": np.int64,
        }
        conversions = 0
        for col, dtype in type_map.items():
            if col in df.columns and df[col].dtype != np.dtype(dtype):
                try:
                    df[col] = df[col].astype(dtype)
                    conversions += 1
                except Exception as e:
                    logger.warning(f"   ⚠️  {col}: {e}")
        logger.info(f"   ✅ {conversions} columns converted")
        return df

    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = df.isnull().sum().sum()
        if missing == 0:
            logger.info("🔧 No missing values ✅")
            self.stats["missing_before"] = 0
            return df

        logger.info(f"🔧 Handling {missing:,} missing values ({self.handle_missing})")
        if self.handle_missing == "drop":
            df = df.dropna()
        elif self.handle_missing == "fill_mean":
            df = df.fillna(df.mean(numeric_only=True))
        elif self.handle_missing == "fill_median":
            df = df.fillna(df.median(numeric_only=True))
        elif self.handle_missing == "fill_zero":
            df = df.fillna(0)

        self.stats["missing_before"] = int(missing)
        self.stats["missing_after"] = int(df.isnull().sum().sum())
        return df

    def _remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        duplicates = df.duplicated().sum()
        if duplicates == 0:
            logger.info("🔧 No duplicates ✅")
            self.stats["duplicates_removed"] = 0
            return df

        logger.info(f"🔧 Removing {duplicates:,} duplicates")
        df = df.drop_duplicates().reset_index(drop=True)
        self.stats["duplicates_removed"] = int(duplicates)
        return df

    def _validate_transaction_types(self, df: pd.DataFrame) -> pd.DataFrame:
        if "type" not in df.columns:
            return df

        logger.info("🔧 Validating transaction types...")
        invalid = ~df["type"].isin(self.VALID_TX_TYPES)
        count = invalid.sum()

        if count > 0:
            logger.warning(f"   ⚠️  Removing {count:,} invalid types")
            df = df[~invalid].reset_index(drop=True)
        else:
            logger.info("   ✅ All types valid")

        self.stats["invalid_types_removed"] = int(count)
        return df

    def _fix_invalid_values(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("🔧 Fixing invalid values...")
        fixes = 0

        if "amount" in df.columns:
            neg = (df["amount"] < 0).sum()
            if neg > 0:
                df = df[df["amount"] >= 0].reset_index(drop=True)
                fixes += neg

        balance_cols = ["oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
        for col in balance_cols:
            if col in df.columns:
                neg = (df[col] < 0).sum()
                if neg > 0:
                    df.loc[df[col] < 0, col] = 0
                    fixes += neg

        if "step" in df.columns:
            invalid = ((df["step"] < 1) | (df["step"] > 744))
            if invalid.sum() > 0:
                df = df[~invalid].reset_index(drop=True)
                fixes += invalid.sum()

        if "isFraud" in df.columns:
            invalid = ~df["isFraud"].isin([0, 1])
            if invalid.sum() > 0:
                df = df[~invalid].reset_index(drop=True)
                fixes += invalid.sum()

        self.stats["invalid_values_fixed"] = int(fixes)
        logger.info(f"   ✅ {fixes} fixes applied" if fixes > 0 else "   ✅ No invalid values")
        return df

    def _handle_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        if "amount" not in df.columns:
            return df

        logger.info(f"🔧 Handling outliers ({self.outlier_method})...")
        original = len(df)

        if self.outlier_method == "iqr":
            normal = df[df["isFraud"] == 0] if "isFraud" in df.columns else df
            q1 = normal["amount"].quantile(0.25)
            q3 = normal["amount"].quantile(0.75)
            iqr = q3 - q1
            upper = q3 + 3 * iqr

            if "isFraud" in df.columns:
                mask = (df["isFraud"] == 0) & (df["amount"] > upper)
            else:
                mask = df["amount"] > upper

            df = df[~mask].reset_index(drop=True)

        elif self.outlier_method == "zscore":
            mean = df["amount"].mean()
            std = df["amount"].std()
            if std > 0:
                z = np.abs((df["amount"] - mean) / std)
                mask = z > self.outlier_threshold
                if "isFraud" in df.columns:
                    mask = mask & (df["isFraud"] == 0)
                df = df[~mask].reset_index(drop=True)

        removed = original - len(df)
        self.stats["outliers_removed"] = int(removed)
        logger.info(f"   ✅ Removed {removed:,} outliers" if removed > 0 else "   ✅ No outliers")
        return df

    def _check_balance_inconsistencies(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("🔧 Checking balance inconsistencies...")
        required = ["amount", "oldbalanceOrg", "newbalanceOrig"]
        if not all(col in df.columns for col in required):
            return df

        expected = (df["oldbalanceOrg"] - df["amount"]).clip(lower=0)
        discrepancy = np.abs(df["newbalanceOrig"] - expected)
        inconsistent = (discrepancy > 0.01).sum()

        if inconsistent > 0:
            logger.info(f"   ⚠️  {inconsistent:,} balance inconsistencies (may be legitimate)")
        else:
            logger.info("   ✅ All balances consistent")

        self.stats["balance_inconsistencies"] = int(inconsistent)
        return df

    def get_stats(self) -> Dict[str, Any]:
        return self.stats.copy()

    def print_stats(self) -> None:
        print("\n📊 CLEANING STATISTICS")
        for k, v in self.stats.items():
            print(f"   {k}: {v}")


def clean_data(
    df: pd.DataFrame,
    remove_duplicates: bool = True,
    handle_missing: str = "drop",
    outlier_method: str = "none",
) -> pd.DataFrame:
    cleaner = DataCleaner(
        remove_duplicates=remove_duplicates,
        handle_missing=handle_missing,
        outlier_method=outlier_method,
    )
    return cleaner.clean(df)


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    original = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    logger.info(f"Removed {original - len(df):,} duplicates")
    return df


def handle_missing_values(df: pd.DataFrame, strategy: str = "drop") -> pd.DataFrame:
    if strategy == "drop":
        return df.dropna().reset_index(drop=True)
    elif strategy == "fill_mean":
        return df.fillna(df.mean(numeric_only=True))
    elif strategy == "fill_median":
        return df.fillna(df.median(numeric_only=True))
    elif strategy == "fill_zero":
        return df.fillna(0)
    return df


def handle_outliers(df: pd.DataFrame, column: str, method: str = "iqr") -> pd.DataFrame:
    cleaner = DataCleaner(outlier_method=method)
    return cleaner._handle_outliers(df)


if __name__ == "__main__":
    print("🧪 Testing Data Cleaner\n")
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from data_loader import load_raw_data

    df = load_raw_data(nrows=10000)
    cleaner = DataCleaner()
    cleaned = cleaner.clean(df)
    cleaner.print_stats()
