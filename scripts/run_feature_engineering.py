"""
Financial Fraud Detection - Feature Engineering Runner

Orchestrates feature engineering pipeline:
1. Load cleaned data from data/processed/cleaned_transactions.csv
2. Create engineered features
3. Save to data/processed/fraud_features.csv
4. Save model-ready data to data/processed/model_ready_data.csv

Usage:
    python scripts/run_feature_engineering.py
    python scripts/run_feature_engineering.py --input data/processed/cleaned_transactions.csv
    python scripts/run_feature_engineering.py --sample-size 100000
    python scripts/run_feature_engineering.py --verbose

Files Created :
    data/processed/fraud_features.csv
    data/processed/model_ready_data.csv
"""

"""
Financial Fraud Detection - Feature Engineering Runner
Memory-optimized for 6M+ row datasets.
"""

import argparse
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from loguru import logger


# ============================================================
# PATH SETUP
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "ml-pipeline"))

warnings.filterwarnings("ignore")


# ============================================================
# PATHS
# ============================================================
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"

CLEANED_TRANSACTIONS = PROCESSED_DIR / "cleaned_transactions.csv"
RAW_DATASET = DATA_DIR / "raw" / "Synthetic_Financial_datasets_log.csv"

FRAUD_FEATURES = PROCESSED_DIR / "fraud_features.csv"
MODEL_READY_DATA = PROCESSED_DIR / "model_ready_data.csv"


# ============================================================
# DTYPE OPTIMIZATION
# ============================================================
# Enforce compact dtypes at load time (saves ~60% RAM)
READ_DTYPES = {
    "step": "int32",
    "type": "category",
    "amount": "float32",
    "nameOrig": "object",
    "oldbalanceOrg": "float32",
    "newbalanceOrig": "float32",
    "nameDest": "object",
    "oldbalanceDest": "float32",
    "newbalanceDest": "float32",
    "isFraud": "int8",
    "isFlaggedFraud": "int8",
}


def optimize_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Downcast numeric columns to save memory."""
    for col in df.select_dtypes(include=["float64"]).columns:
        df[col] = pd.to_numeric(df[col], downcast="float")
    for col in df.select_dtypes(include=["int64"]).columns:
        df[col] = pd.to_numeric(df[col], downcast="integer")
    return df


# ============================================================
# FEATURE ENGINEER
# ============================================================
class FeatureEngineer:
    """Creates engineered features for fraud detection (memory-optimized)."""

    VALID_TX_TYPES = {"CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"}

    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self.stats = {}

    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("🔧 Starting feature engineering...")
        logger.info(f"   Input: {df.shape}  |  Mem: {df.memory_usage(deep=True).sum()/1e6:.1f} MB")

        initial_cols = df.shape[1]
        df = df.copy()

        df = self._balance_features(df)
        df = self._amount_features(df)
        df = self._time_features(df)
        df = self._encode_categorical(df)
        df = self._interaction_features(df)
        df = self._cleanup(df)

        new_cols = df.shape[1] - initial_cols
        self.stats = {
            "original_features": initial_cols,
            "final_features": df.shape[1],
            "new_features": new_cols,
        }

        logger.info("=" * 60)
        logger.info("✅ Feature engineering complete!")
        logger.info(f"   Original: {initial_cols} | Final: {df.shape[1]} | New: {new_cols}")
        logger.info(f"   Final Mem: {df.memory_usage(deep=True).sum()/1e6:.1f} MB")
        logger.info("=" * 60)

        return df

    # ---------- balance features ----------
    def _balance_features(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("🔧 [1/5] Balance features...")

        old_o = df["oldbalanceOrg"].astype("float32")
        new_o = df["newbalanceOrig"].astype("float32")
        old_d = df["oldbalanceDest"].astype("float32")
        new_d = df["newbalanceDest"].astype("float32")
        amt   = df["amount"].astype("float32")

        df["balance_change_orig"]  = (new_o - old_o).astype("float32")
        df["balance_ratio_orig"]   = (new_o / (old_o + 1)).astype("float32")
        df["balance_drained_orig"] = ((old_o - new_o) / (old_o + 1)).astype("float32")
        df["sender_zero_after"]    = (new_o == 0).astype("int8")
        df["sender_had_balance"]   = (old_o > 0).astype("int8")

        df["balance_change_dest"]  = (new_d - old_d).astype("float32")
        df["balance_ratio_dest"]   = (new_d / (old_d + 1)).astype("float32")
        df["receiver_zero_before"] = (old_d == 0).astype("int8")

        df["balance_diff_orig"] = (old_o - new_o - amt).astype("float32")
        df["balance_diff_dest"] = (new_d - old_d - amt).astype("float32")

        logger.info("   ✅ 10 balance features")
        return df

    # ---------- amount features ----------
    def _amount_features(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("🔧 [2/5] Amount features...")

        amt = df["amount"].astype("float32")
        old_o = df["oldbalanceOrg"].astype("float32")

        df["amount_to_balance_ratio"] = (amt / (old_o + 1)).astype("float32")
        df["amount_over_balance"]     = (amt > old_o).astype("int8")
        df["amount_equal_balance"]    = (amt == old_o).astype("int8")
        df["log_amount"]              = np.log1p(amt).astype("float32")

        # rank(pct=True) forces float64 → cast down
        df["amount_percentile"] = df["amount"].rank(pct=True).astype("float32")

        df["amount_category"] = pd.cut(
            amt,
            bins=[0, 1000, 10000, 100000, 1000000, float("inf")],
            labels=["micro", "small", "medium", "large", "huge"],
        )

        logger.info("   ✅ 6 amount features")
        return df

    # ---------- time features ----------
    def _time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("🔧 [3/5] Time features...")

        step = df["step"].astype("int32")
        df["hour_of_day"]   = (step % 24).astype("int8")
        df["day_of_month"]  = (step // 24).astype("int16")
        df["week_of_month"] = (df["day_of_month"] // 7).astype("int8")

        df["hour_sin"] = np.sin(2 * np.pi * df["hour_of_day"] / 24).astype("float32")
        df["hour_cos"] = np.cos(2 * np.pi * df["hour_of_day"] / 24).astype("float32")

        df["is_business_hours"] = ((df["hour_of_day"] >= 9) & (df["hour_of_day"] <= 17)).astype("int8")
        df["is_night"]          = ((df["hour_of_day"] < 6) | (df["hour_of_day"] > 22)).astype("int8")
        df["is_weekend"]        = (df["day_of_month"] % 7 >= 5).astype("int8")

        logger.info("   ✅ 8 time features")
        return df

    # ---------- categorical encoding ----------
    def _encode_categorical(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("🔧 [4/5] Encoding categoricals...")

        if "type" in df.columns:
            dummies = pd.get_dummies(df["type"], prefix="type", drop_first=False)
            dummies = dummies.astype("int8")
            df = pd.concat([df.drop(columns=["type"]), dummies], axis=1)

        if "amount_category" in df.columns:
            dummies = pd.get_dummies(df["amount_category"], prefix="amount_cat", drop_first=False)
            dummies = dummies.astype("int8")
            df = pd.concat([df.drop(columns=["amount_category"]), dummies], axis=1)

        if "nameDest" in df.columns:
            df["is_merchant"] = df["nameDest"].str.startswith("M").astype("int8")

        # any leftover bools -> int8
        for col in df.select_dtypes("bool").columns:
            df[col] = df[col].astype("int8")

        logger.info(f"   ✅ Encoding done. Columns: {df.shape[1]}")
        return df

    # ---------- interaction features ----------
    def _interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("🔧 [5/5] Interaction features...")

        amt = df["amount"].astype("float32")

        if "type_TRANSFER" in df.columns:
            df["transfer_amount"] = (amt * df["type_TRANSFER"]).astype("float32")

        if "type_CASH_OUT" in df.columns:
            df["cashout_amount"] = (amt * df["type_CASH_OUT"]).astype("float32")

        df["high_amount_transfer"] = (
            (amt > 100000) & (df.get("type_TRANSFER", 0) == 1)
        ).astype("int8")

        df["drained_transfer"] = (
            (df["sender_zero_after"] == 1) & (df.get("type_TRANSFER", 0) == 1)
        ).astype("int8")

        df["large_cashout"] = (
            (amt > 50000) & (df.get("type_CASH_OUT", 0) == 1)
        ).astype("int8")

        logger.info("   ✅ 5 interaction features")
        return df

    # ---------- cleanup ----------
    def _cleanup(self, df: pd.DataFrame) -> pd.DataFrame:
        drop_cols = ["nameOrig", "nameDest", "isFlaggedFraud"]
        df = df.drop(columns=[c for c in drop_cols if c in df.columns])

        # Only replace inf/nan in numeric columns (avoids expensive object scan)
        num_cols = df.select_dtypes(include=[np.number]).columns
        df[num_cols] = df[num_cols].replace([np.inf, -np.inf], 0).fillna(0)

        return df

    def get_stats(self):
        return self.stats.copy()


# ============================================================
# MAIN RUNNER
# ============================================================
def run_feature_engineering(
    input_path: Optional[Path] = None,
    sample_size: Optional[int] = None,
    verbose: bool = False,
    chunked_save: bool = True,
) -> bool:
    start_time = time.time()

    print(f"\n{'=' * 70}")
    print("🔧 FINANCIAL FRAUD DETECTION - FEATURE ENGINEERING")
    print(f"{'=' * 70}")
    print(f"📅 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # ---- Determine input file ----
    if input_path:
        source = Path(input_path)
    elif CLEANED_TRANSACTIONS.exists():
        source = CLEANED_TRANSACTIONS
        logger.info(f"📥 Using: {source.name}")
    elif RAW_DATASET.exists():
        source = RAW_DATASET
        logger.warning(f"⚠️  Cleaned not found, using raw: {source.name}")
    else:
        print("\n❌ No input file found!")
        print("   Run first: python scripts/run_data_pipeline.py\n")
        return False

    # ---- Load with dtype optimization ----
    try:
        logger.info(f"📥 Loading: {source}")
        read_kwargs: dict = {"dtype": READ_DTYPES}
        if sample_size:
            read_kwargs["nrows"] = sample_size
            logger.info(f"   Sample: {sample_size:,} rows")

        try:
            df = pd.read_csv(source, **read_kwargs)
        except (ValueError, KeyError):
            # Fallback: unknown columns → load & downcast
            logger.warning("   ⚠️  Schema mismatch, loading then downcasting...")
            df = pd.read_csv(source, nrows=sample_size)
            df = optimize_dtypes(df)

        mem_mb = df.memory_usage(deep=True).sum() / 1e6
        logger.info(f"✅ Loaded: {len(df):,} rows × {df.shape[1]} cols  |  {mem_mb:.1f} MB")
    except Exception as e:
        logger.error(f"❌ Load failed: {e}")
        return False

    # ---- Create features ----
    try:
        engineer = FeatureEngineer(verbose=verbose)
        features_df = engineer.create_features(df)
        del df  # free original
    except MemoryError as e:
        logger.error(f"❌ Out of memory: {e}")
        logger.error("   💡 Try: --sample-size 1000000")
        return False
    except Exception as e:
        logger.error(f"❌ Feature engineering failed: {e}")
        if verbose:
            import traceback
            traceback.print_exc()
        return False

    # ---- Save fraud_features.csv ----
    try:
        FRAUD_FEATURES.parent.mkdir(parents=True, exist_ok=True)
        logger.info(f"💾 Saving: {FRAUD_FEATURES}")
        features_df.to_csv(FRAUD_FEATURES, index=False)
        size_mb = FRAUD_FEATURES.stat().st_size / (1024 * 1024)
        logger.info(f"✅ Saved: {len(features_df):,} rows ({size_mb:.2f} MB)")
    except Exception as e:
        logger.error(f"❌ Save failed: {e}")
        return False

    # ---- Save model_ready_data.csv (copy via file, no memory hit) ----
    try:
        import shutil
        logger.info(f"💾 Saving: {MODEL_READY_DATA}")
        shutil.copy2(FRAUD_FEATURES, MODEL_READY_DATA)
        size_mb = MODEL_READY_DATA.stat().st_size / (1024 * 1024)
        logger.info(f"✅ Saved: {len(features_df):,} rows ({size_mb:.2f} MB)")
    except Exception as e:
        logger.error(f"❌ Save failed: {e}")
        return False

    # ---- Summary ----
    elapsed = time.time() - start_time
    stats = engineer.get_stats()

    print(f"\n{'=' * 70}")
    print("📊 SUMMARY")
    print(f"{'=' * 70}")
    print(f"  ⏱️  Duration:          {elapsed:.2f}s")
    print(f"  📥 Input rows:         {len(features_df):,}")
    print(f"  📊 Original features:  {stats['original_features']}")
    print(f"  📊 Final features:     {stats['final_features']}")
    print(f"  ➕ New features:       {stats['new_features']}")
    print(f"  🎯 Fraud rate:         {features_df['isFraud'].mean()*100:.4f}%")
    print()
    print("  📁 FILES CREATED:")
    print(f"     ✅ {FRAUD_FEATURES.relative_to(PROJECT_ROOT)}")
    print(f"     ✅ {MODEL_READY_DATA.relative_to(PROJECT_ROOT)}")
    print()
    print(f"{'=' * 70}\n")

    return True


# ============================================================
# CLI
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Fraud Detection Feature Engineering")
    parser.add_argument("--input", type=str, default=None, help="Input CSV path")
    parser.add_argument("--sample-size", type=int, default=None, help="Row limit for testing")
    parser.add_argument("--verbose", action="store_true", help="Verbose logging")
    args = parser.parse_args()

    success = run_feature_engineering(
        input_path=args.input,
        sample_size=args.sample_size,
        verbose=args.verbose,
    )
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
