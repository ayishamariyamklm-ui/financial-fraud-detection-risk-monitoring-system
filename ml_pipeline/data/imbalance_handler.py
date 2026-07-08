"""Class imbalance handling module.

Provides SMOTE, ADASYN, Random Undersampling, and class weights.
"""

from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd
from loguru import logger

try:
    from imblearn.over_sampling import ADASYN, SMOTE, RandomOverSampler
    from imblearn.under_sampling import RandomUnderSampler
    IMBLEARN_AVAILABLE = True
except ImportError:
    logger.warning("⚠️  imbalanced-learn not installed. pip install imbalanced-learn")
    IMBLEARN_AVAILABLE = False


class ImbalanceHandler:
    """Handle class imbalance in fraud detection."""

    STRATEGIES = ["smote", "adasyn", "random_over", "random_under", "class_weight", "none"]

    def __init__(
        self,
        strategy: str = "smote",
        sampling_ratio: float = 0.1,
        random_state: int = 42,
        k_neighbors: int = 5,
        n_jobs: int = -1,
    ):
        if strategy not in self.STRATEGIES:
            raise ValueError(f"Invalid strategy: {strategy}. Use: {self.STRATEGIES}")

        if strategy not in ("none", "class_weight") and not IMBLEARN_AVAILABLE:
            raise ImportError("imbalanced-learn required. pip install imbalanced-learn")

        self.strategy = strategy
        self.sampling_ratio = sampling_ratio
        self.random_state = random_state
        self.k_neighbors = k_neighbors
        self.n_jobs = n_jobs
        self.stats: Dict[str, Any] = {}

    def apply(self, X, y) -> Tuple:
        """Apply imbalance handling strategy."""
        y_series = pd.Series(y) if not isinstance(y, pd.Series) else y
        original_dist = y_series.value_counts().to_dict()

        logger.info(f"🔄 Strategy: {self.strategy}")
        logger.info(f"   Before: {original_dist}")

        if self.strategy == "none":
            self.stats = {"strategy": "none", "original": original_dist, "resampled": original_dist}
            return X, y

        if self.strategy == "class_weight":
            weights = self.get_class_weights(y)
            self.stats = {"strategy": "class_weight", "class_weights": weights}
            logger.info(f"   Weights: {weights}")
            return X, y

        # Some type stubs for imbalanced-learn expect sampling_strategy to be str;
        # cast to Any to satisfy type checkers while allowing float/dict inputs at runtime.
        from typing import cast
        ss = cast(Any, self.sampling_ratio)

        if self.strategy == "smote":
            sampler = SMOTE(sampling_strategy=ss, random_state=self.random_state,
                            k_neighbors=self.k_neighbors, n_jobs=self.n_jobs)
        elif self.strategy == "adasyn":
            sampler = ADASYN(sampling_strategy=ss, random_state=self.random_state,
                             n_neighbors=self.k_neighbors, n_jobs=self.n_jobs)
        elif self.strategy == "random_over":
            sampler = RandomOverSampler(sampling_strategy=ss, random_state=self.random_state)
        elif self.strategy == "random_under":
            sampler = RandomUnderSampler(sampling_strategy=ss, random_state=self.random_state)
        else:
            return X, y

        res = cast(Tuple[Any, Any], sampler.fit_resample(X, y))
        X_res, y_res = res
        y_res_series = pd.Series(y_res) if not isinstance(y_res, pd.Series) else y_res
        resampled_dist = y_res_series.value_counts().to_dict()

        self.stats = {
            "strategy": self.strategy,
            "original": {str(k): int(v) for k, v in original_dist.items()},
            "resampled": {str(k): int(v) for k, v in resampled_dist.items()},
            "original_size": len(y),
            "resampled_size": len(y_res),
        }

        logger.info(f"   After:  {resampled_dist}")
        logger.info(f"   Size:   {len(y):,} → {len(y_res):,}")

        return X_res, y_res

    @staticmethod
    def get_class_weights(y) -> Dict[int, float]:
        """Calculate balanced class weights."""
        from sklearn.utils.class_weight import compute_class_weight
        y_arr = np.asarray(y)
        classes = np.unique(y_arr)
        weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_arr)
        return {int(c): float(w) for c, w in zip(classes, weights)}

    def get_stats(self) -> Dict[str, Any]:
        return self.stats.copy()

    def print_stats(self) -> None:
        print("\n📊 IMBALANCE STATS")
        for k, v in self.stats.items():
            print(f"   {k}: {v}")


def apply_smote(X, y, sampling_ratio: float = 0.1, random_state: int = 42) -> Tuple:
    return ImbalanceHandler(strategy="smote", sampling_ratio=sampling_ratio, random_state=random_state).apply(X, y)


def apply_adasyn(X, y, sampling_ratio: float = 0.1, random_state: int = 42) -> Tuple:
    return ImbalanceHandler(strategy="adasyn", sampling_ratio=sampling_ratio, random_state=random_state).apply(X, y)


def apply_random_undersample(X, y, sampling_ratio: float = 0.5, random_state: int = 42) -> Tuple:
    return ImbalanceHandler(strategy="random_under", sampling_ratio=sampling_ratio, random_state=random_state).apply(X, y)


def get_class_weights(y) -> Dict[int, float]:
    return ImbalanceHandler.get_class_weights(y)


if __name__ == "__main__":
    print("🧪 Testing Imbalance Handler\n")
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from data_loader import load_raw_data

    df = load_raw_data(nrows=10000)
    y = df["isFraud"]
    X = df.drop(columns=["isFraud", "nameOrig", "nameDest", "type"])

    print(f"Original: Normal={int((y==0).sum()):,} Fraud={int((y==1).sum()):,}")

    handler = ImbalanceHandler(strategy="smote", sampling_ratio=0.1)
    X_res, y_res = handler.apply(X, y)
    handler.print_stats()

    weights = get_class_weights(y)
    print(f"\nClass weights: {weights}")
