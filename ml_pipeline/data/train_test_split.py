"""Train/Test/Validation splitting module.

Provides stratified splitting preserving class distribution.
"""

from pathlib import Path
from typing import Dict, Optional

import pandas as pd
from loguru import logger
from sklearn.model_selection import train_test_split as sklearn_split


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


class DataSplitter:
    """Split data into train/validation/test."""

    def __init__(
        self,
        test_size: float = 0.15,
        validation_size: float = 0.15,
        stratify: bool = True,
        random_state: int = 42,
        shuffle: bool = True,
    ):
        if test_size + validation_size >= 1.0:
            raise ValueError("test_size + validation_size must be < 1.0")

        self.test_size = test_size
        self.validation_size = validation_size
        self.stratify = stratify
        self.random_state = random_state
        self.shuffle = shuffle

    def split(
        self, df: pd.DataFrame, target_col: str = "isFraud"
    ) -> Dict[str, pd.DataFrame]:
        """Split data into train/validation/test."""
        logger.info("🔀 Splitting data...")
        logger.info(f"   Test: {self.test_size:.1%} | Val: {self.validation_size:.1%} | Train: {1-self.test_size-self.validation_size:.1%}")

        if target_col not in df.columns:
            raise ValueError(f"'{target_col}' not in DataFrame")

        y = df[target_col]
        X = df.drop(columns=[target_col])

        stratify_arr = y if self.stratify else None

        X_temp, X_test, y_temp, y_test = sklearn_split(
            X, y, test_size=self.test_size, stratify=stratify_arr,
            random_state=self.random_state, shuffle=self.shuffle,
        )

        val_adjusted = self.validation_size / (1 - self.test_size)
        stratify_arr = y_temp if self.stratify else None

        X_train, X_val, y_train, y_val = sklearn_split(
            X_temp, y_temp, test_size=val_adjusted, stratify=stratify_arr,
            random_state=self.random_state, shuffle=self.shuffle,
        )

        train_df = X_train.copy(); train_df[target_col] = y_train
        val_df = X_val.copy(); val_df[target_col] = y_val
        test_df = X_test.copy(); test_df[target_col] = y_test

        logger.info(f"   Train:      {len(train_df):>8,} ({y_train.mean()*100:.4f}% fraud)")
        logger.info(f"   Validation: {len(val_df):>8,} ({y_val.mean()*100:.4f}% fraud)")
        logger.info(f"   Test:       {len(test_df):>8,} ({y_test.mean()*100:.4f}% fraud)")

        return {"train": train_df, "validation": val_df, "test": test_df}

    def time_split(
        self, df: pd.DataFrame, time_col: str = "step", target_col: str = "isFraud"
    ) -> Dict[str, pd.DataFrame]:
        """Split by time for temporal validation."""
        logger.info("⏱️  Time-based splitting...")
        df = df.sort_values(time_col).reset_index(drop=True)
        n = len(df)
        train_end = int(n * (1 - self.test_size - self.validation_size))
        val_end = int(n * (1 - self.test_size))

        return {
            "train": df.iloc[:train_end].reset_index(drop=True),
            "validation": df.iloc[train_end:val_end].reset_index(drop=True),
            "test": df.iloc[val_end:].reset_index(drop=True),
        }

    def save_splits(
        self, splits: Dict[str, pd.DataFrame], output_dir: Optional[Path] = None
    ) -> Dict[str, Path]:
        """Save splits to CSV (per YOUR structure)."""
        output_dir = output_dir or PROCESSED_DIR
        output_dir.mkdir(parents=True, exist_ok=True)

        file_names = {"train": "train_data.csv", "validation": "validation_data.csv", "test": "test_data.csv"}
        saved = {}

        logger.info("💾 Saving splits...")
        for name, df in splits.items():
            filename = file_names.get(name, f"{name}_data.csv")
            path = output_dir / filename
            df.to_csv(path, index=False)
            size_mb = path.stat().st_size / (1024 * 1024)
            saved[name] = path
            logger.info(f"   ✅ {filename}: {len(df):,} rows ({size_mb:.2f} MB)")

        return saved


def split_data(
    df: pd.DataFrame, target_col: str = "isFraud",
    test_size: float = 0.15, validation_size: float = 0.15,
    stratify: bool = True, random_state: int = 42,
) -> Dict[str, pd.DataFrame]:
    splitter = DataSplitter(test_size=test_size, validation_size=validation_size,
                             stratify=stratify, random_state=random_state)
    return splitter.split(df, target_col)


def stratified_split(
    df: pd.DataFrame, target_col: str = "isFraud",
    test_size: float = 0.15, validation_size: float = 0.15,
) -> Dict[str, pd.DataFrame]:
    return split_data(df, target_col, test_size, validation_size, stratify=True)


def save_splits(splits: Dict[str, pd.DataFrame], output_dir: Optional[Path] = None) -> Dict[str, Path]:
    return DataSplitter().save_splits(splits, output_dir)


if __name__ == "__main__":
    print("🧪 Testing Data Splitter\n")
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from data_loader import load_raw_data

    df = load_raw_data(nrows=10000)
    splitter = DataSplitter(test_size=0.2, validation_size=0.1)
    splits = splitter.split(df)

    for name, split_df in splits.items():
        print(f"   {name}: {len(split_df):,} rows, {split_df['isFraud'].mean()*100:.4f}% fraud")
