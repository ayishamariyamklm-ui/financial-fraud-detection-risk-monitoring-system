"""Feature store for managing engineered features.

Save, load, verify, and get metadata.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from loguru import logger


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


class FeatureStore:
    """Manage engineered features."""

    def __init__(self, storage_dir: Optional[Path] = None):
        self.storage_dir = storage_dir or PROCESSED_DIR
        self.storage_dir.mkdir(parents=True, exist_ok=True)

    def save_features(
        self, df: pd.DataFrame, filename: str = "fraud_features.csv",
        create_model_ready: bool = True,
    ) -> Path:
        """Save features to data/processed/."""
        path = self.storage_dir / filename
        logger.info(f"💾 Saving: {path}")

        df.to_csv(path, index=False)
        size_mb = path.stat().st_size / (1024 * 1024)
        logger.info(f"✅ Saved: {len(df):,} rows ({size_mb:.2f} MB)")

        if create_model_ready and filename != "model_ready_data.csv":
            mr_path = self.storage_dir / "model_ready_data.csv"
            df.to_csv(mr_path, index=False)
            logger.info(f"✅ Saved: {mr_path.name}")

        return path

    def load_features(
        self, filename: str = "fraud_features.csv", nrows: Optional[int] = None
    ) -> pd.DataFrame:
        """Load features from data/processed/."""
        path = self.storage_dir / filename
        if not path.exists():
            raise FileNotFoundError(
                f"❌ Not found: {path}\n"
                "Run: python scripts/run_feature_engineering.py"
            )

        logger.info(f"📥 Loading: {path}")
        df = pd.read_csv(path, nrows=nrows)
        logger.info(f"✅ Loaded: {len(df):,} rows × {df.shape[1]} columns")
        return df

    def get_feature_metadata(
        self, df: Optional[pd.DataFrame] = None, filename: str = "fraud_features.csv"
    ) -> Dict[str, Any]:
        """Get metadata about features."""
        if df is None:
            df = self.load_features(filename)

        numeric = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical = df.select_dtypes(exclude=[np.number]).columns.tolist()
        target = "isFraud"
        features = [c for c in df.columns if c != target]

        return {
            "created_at": datetime.now().isoformat(),
            "total_rows": len(df),
            "total_features": len(features),
            "total_columns": df.shape[1],
            "numeric_count": len(numeric),
            "categorical_count": len(categorical),
            "feature_names": features,
            "target_column": target if target in df.columns else None,
            "target_distribution": (
                df[target].value_counts().to_dict() if target in df.columns else None
            ),
        }

    def list_feature_files(self) -> List[str]:
        """List available feature files."""
        return [f.name for f in self.storage_dir.glob("*.csv")]

    def verify_features(
        self, df: pd.DataFrame, expected_features: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """Verify feature quality."""
        logger.info("🔍 Verifying features...")
        report = {
            "total_features": df.shape[1],
            "total_rows": len(df),
            "missing_features": [],
            "extra_features": [],
            "features_with_nulls": [],
            "features_with_infinities": [],
            "constant_features": [],
            "is_valid": True,
        }

        if expected_features:
            existing = set(df.columns)
            expected = set(expected_features)
            report["missing_features"] = list(expected - existing)
            report["extra_features"] = list(existing - expected)
            if report["missing_features"]:
                report["is_valid"] = False

        null_counts = df.isnull().sum()
        report["features_with_nulls"] = [
            {"feature": c, "count": int(v)} for c, v in null_counts.items() if v > 0
        ]

        numeric = df.select_dtypes(include=[np.number]).columns
        for col in numeric:
            inf_count = int(np.isinf(df[col]).sum())
            if inf_count > 0:
                report["features_with_infinities"].append({"feature": col, "count": inf_count})

        for col in numeric:
            if df[col].nunique() == 1:
                report["constant_features"].append(col)

        logger.info(f"   Nulls: {len(report['features_with_nulls'])} | Inf: {len(report['features_with_infinities'])} | Const: {len(report['constant_features'])}")
        return report


def save_features(df: pd.DataFrame, filename: str = "fraud_features.csv") -> Path:
    return FeatureStore().save_features(df, filename)


def load_features(filename: str = "fraud_features.csv", nrows: Optional[int] = None) -> pd.DataFrame:
    return FeatureStore().load_features(filename, nrows)


def get_feature_metadata(
    df: Optional[pd.DataFrame] = None, filename: str = "fraud_features.csv"
) -> Dict[str, Any]:
    return FeatureStore().get_feature_metadata(df, filename)


if __name__ == "__main__":
    import sys

    print("🧪 Testing Feature Store\n")
    store = FeatureStore()

    files = store.list_feature_files()
    print(f"📁 Available files:")
    for f in files:
        print(f"   • {f}")

    if not files:
        print("   ⚠️  No files. Run: python scripts/run_feature_engineering.py")
    elif "fraud_features.csv" in files:
        df = store.load_features("fraud_features.csv", nrows=1000)
        meta = store.get_feature_metadata(df)
        print(f"\n📊 Metadata:")
        print(f"   Rows: {meta['total_rows']:,}")
        print(f"   Features: {meta['total_features']}")

        report = store.verify_features(df)
        print(f"   Valid: {'✅' if report['is_valid'] else '⚠️'}")
