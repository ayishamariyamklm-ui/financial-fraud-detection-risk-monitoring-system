"""Data loading module for Financial Fraud Detection.

Loads raw CSV, processed files, and sample data.
All paths follow YOUR exact project structure.
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Union

import pandas as pd
from loguru import logger


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SAMPLE_DIR = PROJECT_ROOT / "data" / "sample"

RAW_DATASET = RAW_DIR / "Synthetic_Financial_datasets_log.csv"

EXPECTED_COLUMNS = [
    "step", "type", "amount", "nameOrig", "oldbalanceOrg",
    "newbalanceOrig", "nameDest", "oldbalanceDest",
    "newbalanceDest", "isFraud", "isFlaggedFraud",
]


class DataLoader:
    """Handles loading fraud detection data."""

    def __init__(self, project_root: Optional[Path] = None):
        self.project_root = project_root or PROJECT_ROOT
        self.raw_dir = self.project_root / "data" / "raw"
        self.interim_dir = self.project_root / "data" / "interim"
        self.processed_dir = self.project_root / "data" / "processed"
        self.sample_dir = self.project_root / "data" / "sample"

        for d in [self.interim_dir, self.processed_dir, self.sample_dir]:
            d.mkdir(parents=True, exist_ok=True)

    def load_raw(
        self,
        filename: str = "Synthetic_Financial_datasets_log.csv",
        nrows: Optional[int] = None,
        usecols: Optional[list] = None,
    ) -> pd.DataFrame:
        """Load raw dataset from data/raw/."""
        file_path = self.raw_dir / filename

        if not file_path.exists():
            raise FileNotFoundError(
                f"❌ Raw dataset not found: {file_path}\n"
                "Download from: https://www.kaggle.com/datasets/"
                "sriharshaeedala/financial-fraud-detection-dataset"
            )

        logger.info(f"📥 Loading: {filename}")
        if nrows:
            logger.info(f"   Sample: {nrows:,} rows")

        df = pd.read_csv(file_path, nrows=nrows, usecols=usecols)
        logger.info(f"✅ Loaded: {len(df):,} rows × {df.shape[1]} columns")
        return df

    def load_raw_in_chunks(
        self,
        filename: str = "Synthetic_Financial_datasets_log.csv",
        chunk_size: int = 100_000,
    ) -> Iterator[pd.DataFrame]:
        """Load raw dataset in chunks."""
        file_path = self.raw_dir / filename
        if not file_path.exists():
            raise FileNotFoundError(f"❌ Not found: {file_path}")

        logger.info(f"📥 Loading in chunks: {filename} (chunk={chunk_size:,})")
        for i, chunk in enumerate(pd.read_csv(file_path, chunksize=chunk_size), 1):
            logger.info(f"   Chunk {i}: {len(chunk):,} rows")
            yield chunk

    def load_interim(self, filename: str) -> pd.DataFrame:
        """Load interim data."""
        file_path = self.interim_dir / filename
        if not file_path.exists():
            raise FileNotFoundError(f"❌ Not found: {file_path}")
        logger.info(f"📥 Loading interim: {filename}")
        df = pd.read_csv(file_path)
        logger.info(f"✅ Loaded: {len(df):,} rows")
        return df

    def load_processed(self, filename: str) -> pd.DataFrame:
        """Load processed data."""
        file_path = self.processed_dir / filename
        if not file_path.exists():
            raise FileNotFoundError(f"❌ Not found: {file_path}")
        logger.info(f"📥 Loading processed: {filename}")
        df = pd.read_csv(file_path)
        logger.info(f"✅ Loaded: {len(df):,} rows")
        return df

    def load_train_data(self) -> pd.DataFrame:
        return self.load_processed("train_data.csv")

    def load_validation_data(self) -> pd.DataFrame:
        return self.load_processed("validation_data.csv")

    def load_test_data(self) -> pd.DataFrame:
        return self.load_processed("test_data.csv")

    def load_features(self) -> pd.DataFrame:
        return self.load_processed("fraud_features.csv")

    def load_model_ready(self) -> pd.DataFrame:
        return self.load_processed("model_ready_data.csv")

    def load_cleaned_transactions(self) -> pd.DataFrame:
        return self.load_processed("cleaned_transactions.csv")

    def load_sample(self, filename: str) -> Union[pd.DataFrame, Dict]:
        """Load sample data."""
        file_path = self.sample_dir / filename
        if not file_path.exists():
            raise FileNotFoundError(f"❌ Not found: {file_path}")
        logger.info(f"📥 Loading sample: {filename}")
        if filename.endswith(".json"):
            with open(file_path, "r", encoding="utf-8") as f:
                return json.load(f)
        df = pd.read_csv(file_path)
        logger.info(f"✅ Loaded: {len(df):,} rows")
        return df

    def load_sample_fraud(self) -> Union[pd.DataFrame, Dict]:
        return self.load_sample("sample_fraud_transactions.csv")

    def load_sample_normal(self) -> Union[pd.DataFrame, Dict]:
        return self.load_sample("sample_normal_transactions.csv")

    def load_sample_prediction_input(self) -> Union[pd.DataFrame, Dict]:
        return self.load_sample("sample_prediction_input.json")

    def save_interim(self, df: pd.DataFrame, filename: str) -> Path:
        return self._save(df, self.interim_dir / filename)

    def save_processed(self, df: pd.DataFrame, filename: str) -> Path:
        return self._save(df, self.processed_dir / filename)

    def save_sample(self, df: pd.DataFrame, filename: str) -> Path:
        return self._save(df, self.sample_dir / filename)

    def _save(self, df: pd.DataFrame, file_path: Path) -> Path:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        logger.info(f"💾 Saving: {file_path}")
        df.to_csv(file_path, index=False)
        size_mb = file_path.stat().st_size / (1024 * 1024)
        logger.info(f"✅ Saved: {len(df):,} rows ({size_mb:.2f} MB)")
        return file_path

    def list_files(self, directory: str = "raw") -> List[str]:
        dir_map = {"raw": self.raw_dir, "interim": self.interim_dir,
                    "processed": self.processed_dir, "sample": self.sample_dir}
        target = dir_map.get(directory)
        if not target:
            raise ValueError(f"Invalid: {directory}")
        return [f.name for f in target.iterdir() if f.is_file()]


_loader: Optional[DataLoader] = None


def get_loader() -> DataLoader:
    global _loader
    if _loader is None:
        _loader = DataLoader()
    return _loader


def load_raw_data(
    filename: str = "Synthetic_Financial_datasets_log.csv",
    nrows: Optional[int] = None,
) -> pd.DataFrame:
    return get_loader().load_raw(filename, nrows=nrows)


def load_processed_data(filename: str) -> pd.DataFrame:
    return get_loader().load_processed(filename)


def load_sample_data(filename: str) -> Union[pd.DataFrame, Dict]:
    return get_loader().load_sample(filename)


def save_data(df: pd.DataFrame, filename: str, subdir: str = "processed") -> Path:
    loader = get_loader()
    if subdir == "interim":
        return loader.save_interim(df, filename)
    elif subdir == "processed":
        return loader.save_processed(df, filename)
    elif subdir == "sample":
        return loader.save_sample(df, filename)
    raise ValueError(f"Invalid subdir: {subdir}")


if __name__ == "__main__":
    print("🧪 Testing Data Loader\n")
    loader = DataLoader()
    try:
        df = loader.load_raw(nrows=1000)
        print(f"✅ Loaded {len(df):,} rows")
        print(f"📊 Columns: {df.columns.tolist()}")
        print(f"🎯 Fraud rate: {df['isFraud'].mean()*100:.4f}%")
    except Exception as e:
        print(f"❌ Error: {e}")

    for subdir in ["raw", "interim", "processed", "sample"]:
        try:
            files = loader.list_files(subdir)
            print(f"\n📁 data/{subdir}/ ({len(files)} files)")
            for f in files[:5]:
                print(f"   • {f}")
        except Exception:
            pass
