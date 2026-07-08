"""
Financial Fraud Detection - Train All Models Runner

Trains and compares multiple ML models:
1. Logistic Regression
2. Random Forest
3. XGBoost
4. LightGBM
5. Isolation Forest

Saves the BEST model as fraud_detection_model.pkl

Usage:
    python scripts/train_all_models.py
    python scripts/train_all_models.py --input data/processed/fraud_features.csv
    python scripts/train_all_models.py --sample-size 100000
    python scripts/train_all_models.py --skip-smote
    python scripts/train_all_models.py --verbose

Files Created (Per YOUR GitHub Structure):
    data/processed/train_data.csv
    data/processed/validation_data.csv
    data/processed/test_data.csv
    models/fraud_detection_model.pkl
    models/preprocessor.pkl
    models/model_metadata.json
    models/model_performance.json
"""

import argparse
import json
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, cast

import joblib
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
# PATHS (Per YOUR GitHub Structure)
# ============================================================
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

FRAUD_FEATURES = PROCESSED_DIR / "fraud_features.csv"
TRAIN_DATA = PROCESSED_DIR / "train_data.csv"
VALIDATION_DATA = PROCESSED_DIR / "validation_data.csv"
TEST_DATA = PROCESSED_DIR / "test_data.csv"

MODEL_FILE = MODELS_DIR / "fraud_detection_model.pkl"
PREPROCESSOR_FILE = MODELS_DIR / "preprocessor.pkl"
METADATA_FILE = MODELS_DIR / "model_metadata.json"
PERFORMANCE_FILE = MODELS_DIR / "model_performance.json"


# ============================================================
# MODEL TRAINER
# ============================================================
class ModelTrainer:
    """Trains and evaluates multiple fraud detection models."""

    def __init__(
        self,
        apply_smote: bool = True,
        smote_ratio: float = 0.1,
        random_state: int = 42,
        verbose: bool = False,
    ):
        self.apply_smote = apply_smote
        self.smote_ratio = smote_ratio
        self.random_state = random_state
        self.verbose = verbose

        self.results = {}
        self.models = {}
        self.scaler = None

    def prepare_data(
        self, features_df: pd.DataFrame, target_col: str = "isFraud"
    ) -> tuple:
        """Split features and target."""
        logger.info("📊 Preparing data...")

        y = features_df[target_col]
        X = features_df.drop(columns=[target_col])

        for col in X.select_dtypes("bool").columns:
            X[col] = X[col].astype(int)

        logger.info(f"   Features: {X.shape[1]}")
        logger.info(f"   Samples:  {len(X):,}")
        logger.info(f"   Fraud:    {y.sum():,} ({y.mean()*100:.4f}%)")

        return X, y

    def split_data(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """Split into train/val/test."""
        from sklearn.model_selection import train_test_split

        logger.info("🔀 Splitting data (70/15/15)...")

        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=0.15, stratify=y, random_state=self.random_state
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=0.176,
            stratify=y_temp, random_state=self.random_state
        )

        logger.info(f"   Train:      {len(X_train):>8,} ({y_train.mean()*100:.4f}% fraud)")
        logger.info(f"   Validation: {len(X_val):>8,} ({y_val.mean()*100:.4f}% fraud)")
        logger.info(f"   Test:       {len(X_test):>8,} ({y_test.mean()*100:.4f}% fraud)")

        return {
            "X_train": X_train, "y_train": y_train,
            "X_val": X_val, "y_val": y_val,
            "X_test": X_test, "y_test": y_test,
        }

    def save_splits(self, splits: Dict[str, Any]) -> None:
        """Save splits to data/processed/."""
        logger.info("💾 Saving data splits...")
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

        for name, path in [("train", TRAIN_DATA), ("validation", VALIDATION_DATA), ("test", TEST_DATA)]:
            df = splits[f"X_{name}"].copy()
            df["isFraud"] = splits[f"y_{name}"]
            df.to_csv(path, index=False)
            logger.info(f"   ✅ {path.name}: {len(df):,} rows")

    def apply_smote_resampling(
        self, X_train: pd.DataFrame, y_train: pd.Series
    ) -> tuple:
        """Apply SMOTE for class imbalance."""
        try:
            from imblearn.over_sampling import SMOTE

            logger.info(f"🔄 Applying SMOTE (ratio: {self.smote_ratio})...")
            logger.info(f"   Before: {y_train.value_counts().to_dict()}")

            smote = SMOTE(
                sampling_strategy=cast(Any, self.smote_ratio),
                random_state=self.random_state,
                n_jobs=-1,
            )
            res = smote.fit_resample(X_train, y_train)
            X_res = pd.DataFrame(res[0], columns=X_train.columns)
            y_res = pd.Series(np.asarray(res[1]), name=y_train.name)

            logger.info(f"   After:  {y_res.value_counts().to_dict()}")
            return X_res, y_res
        except ImportError:
            logger.warning("⚠️  imblearn not installed, skipping SMOTE")
            return X_train, y_train

    def evaluate_model(
        self, name: str, model, X_val, y_val, train_time: float
    ) -> Dict[str, Any]:
        """Evaluate a model."""
        from sklearn.metrics import (f1_score, precision_score,
                                     recall_score, roc_auc_score)

        y_pred = model.predict(X_val)

        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_val)[:, 1]
        elif hasattr(model, "decision_function"):
            y_prob = 1 / (1 + np.exp(-model.decision_function(X_val)))
        else:
            y_prob = y_pred

        if set(np.unique(y_pred)) == {-1, 1}:
            y_pred = np.where(y_pred == -1, 1, 0)

        return {
            "model": name,
            "roc_auc": float(roc_auc_score(y_val, y_prob)),
            "f1_score": float(f1_score(y_val, y_pred, zero_division=0)),
            "precision": float(precision_score(y_val, y_pred, zero_division=0)),
            "recall": float(recall_score(y_val, y_pred, zero_division=0)),
            "train_time": float(train_time),
        }

    def train_all(self, splits: Dict[str, Any]) -> Dict[str, Any]:
        """Train all models."""
        from sklearn.ensemble import IsolationForest, RandomForestClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        import lightgbm as lgb
        import xgboost as xgb

        X_train = splits["X_train"]
        y_train = splits["y_train"]
        X_val = splits["X_val"]
        y_val = splits["y_val"]

        logger.info("\n" + "=" * 60)
        logger.info("🎓 TRAINING MODELS")
        logger.info("=" * 60)

        # 1. Logistic Regression
        try:
            logger.info("\n🎓 [1/5] Logistic Regression...")
            start = time.time()
            self.scaler = StandardScaler()
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_val_scaled = self.scaler.transform(X_val)

            lr = LogisticRegression(
                class_weight="balanced", max_iter=1000,
                n_jobs=-1, random_state=self.random_state
            )
            lr.fit(X_train_scaled, y_train)

            t = time.time() - start
            m = self.evaluate_model("LogisticRegression", lr, X_val_scaled, y_val, t)
            self.results["LogisticRegression"] = m
            self.models["LogisticRegression"] = lr
            logger.info(f"   ✅ {t:.2f}s | ROC-AUC: {m['roc_auc']:.4f} | F1: {m['f1_score']:.4f}")
        except Exception as e:
            logger.error(f"   ❌ {e}")

        # 2. Random Forest
        try:
            logger.info("\n🎓 [2/5] Random Forest...")
            start = time.time()
            rf = RandomForestClassifier(
                n_estimators=100, max_depth=15, min_samples_split=10,
                class_weight="balanced", n_jobs=-1, random_state=self.random_state,
            )
            rf.fit(X_train, y_train)

            t = time.time() - start
            m = self.evaluate_model("RandomForest", rf, X_val, y_val, t)
            self.results["RandomForest"] = m
            self.models["RandomForest"] = rf
            logger.info(f"   ✅ {t:.2f}s | ROC-AUC: {m['roc_auc']:.4f} | F1: {m['f1_score']:.4f}")
        except Exception as e:
            logger.error(f"   ❌ {e}")

        # 3. XGBoost
        try:
            logger.info("\n🎓 [3/5] XGBoost...")
            start = time.time()
            spw = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
            xm = xgb.XGBClassifier(
                n_estimators=200, max_depth=8, learning_rate=0.1,
                scale_pos_weight=spw, eval_metric="auc",
                n_jobs=-1, random_state=self.random_state, tree_method="hist",
            )
            xm.fit(X_train, y_train)

            t = time.time() - start
            m = self.evaluate_model("XGBoost", xm, X_val, y_val, t)
            self.results["XGBoost"] = m
            self.models["XGBoost"] = xm
            logger.info(f"   ✅ {t:.2f}s | ROC-AUC: {m['roc_auc']:.4f} | F1: {m['f1_score']:.4f}")
        except Exception as e:
            logger.error(f"   ❌ {e}")

        # 4. LightGBM
        try:
            logger.info("\n🎓 [4/5] LightGBM...")
            start = time.time()
            lm = lgb.LGBMClassifier(
                n_estimators=200, max_depth=8, learning_rate=0.05,
                num_leaves=63, class_weight="balanced",
                n_jobs=-1, random_state=self.random_state, verbose=-1,
            )
            lm.fit(X_train, y_train)

            t = time.time() - start
            m = self.evaluate_model("LightGBM", lm, X_val, y_val, t)
            self.results["LightGBM"] = m
            self.models["LightGBM"] = lm
            logger.info(f"   ✅ {t:.2f}s | ROC-AUC: {m['roc_auc']:.4f} | F1: {m['f1_score']:.4f}")
        except Exception as e:
            logger.error(f"   ❌ {e}")

        # 5. Isolation Forest
        try:
            logger.info("\n🎓 [5/5] Isolation Forest...")
            start = time.time()
            iso = IsolationForest(
                n_estimators=100, contamination=0.01,
                n_jobs=-1, random_state=self.random_state,
            )
            iso.fit(X_train)

            t = time.time() - start
            m = self.evaluate_model("IsolationForest", iso, X_val, y_val, t)
            self.results["IsolationForest"] = m
            self.models["IsolationForest"] = iso
            logger.info(f"   ✅ {t:.2f}s | ROC-AUC: {m['roc_auc']:.4f} | F1: {m['f1_score']:.4f}")
        except Exception as e:
            logger.error(f"   ❌ {e}")

        return self.results

    def get_best_model(self) -> tuple:
        """Get best model by ROC-AUC."""
        if not self.results:
            return None, None, None
        best = max(self.results.keys(), key=lambda k: self.results[k]["roc_auc"])
        return best, self.models[best], self.results[best]

    def save_artifacts(
        self, best_name: str, best_model,
        X_train: pd.DataFrame, y_train: pd.Series,
    ) -> None:
        """Save model, preprocessor, metadata, performance."""
        MODELS_DIR.mkdir(parents=True, exist_ok=True)

        logger.info("\n💾 SAVING ARTIFACTS")

        # Model
        joblib.dump(best_model, MODEL_FILE)
        size_mb = MODEL_FILE.stat().st_size / (1024 * 1024)
        logger.info(f"   ✅ {MODEL_FILE.name} ({size_mb:.2f} MB)")

        # Preprocessor
        if self.scaler is not None:
            joblib.dump(self.scaler, PREPROCESSOR_FILE)
            logger.info(f"   ✅ {PREPROCESSOR_FILE.name}")

        # Metadata
        meta = {
            "model_name": best_name,
            "model_type": type(best_model).__name__,
            "version": "1.0.0",
            "trained_at": datetime.now().isoformat(),
            "features": X_train.columns.tolist(),
            "feature_count": X_train.shape[1],
            "training_samples": int(len(X_train)),
            "framework": type(best_model).__module__.split(".")[0],
            "framework_versions": self._get_versions(),
            "class_distribution": {
                "normal": int((y_train == 0).sum()),
                "fraud": int((y_train == 1).sum()),
            },
        }
        with open(METADATA_FILE, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, default=str)
        logger.info(f"   ✅ {METADATA_FILE.name}")

        # Performance
        perf = {
            "best_model": best_name,
            "evaluation_date": datetime.now().isoformat(),
            "best_metrics": {
                k: v for k, v in self.results[best_name].items() if k != "model"
            },
            "all_models": [
                {"model": name, **{k: v for k, v in metrics.items() if k != "model"}}
                for name, metrics in self.results.items()
            ],
        }
        with open(PERFORMANCE_FILE, "w", encoding="utf-8") as f:
            json.dump(perf, f, indent=2)
        logger.info(f"   ✅ {PERFORMANCE_FILE.name}")

    def _get_versions(self) -> Dict[str, str]:
        versions = {}
        for pkg in ["sklearn", "xgboost", "lightgbm", "numpy", "pandas"]:
            try:
                mod = __import__(pkg)
                versions[pkg] = getattr(mod, "__version__", "unknown")
            except ImportError:
                pass
        return versions


# ============================================================
# MAIN
# ============================================================
def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Train all fraud detection models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/train_all_models.py
  python scripts/train_all_models.py --sample-size 100000
  python scripts/train_all_models.py --skip-smote
  python scripts/train_all_models.py --verbose
        """,
    )
    parser.add_argument("--input", "-i", type=str, default=None,
                        help="Input CSV (default: data/processed/fraud_features.csv)")
    parser.add_argument("--sample-size", "-n", type=int, default=None,
                        help="Rows to use")
    parser.add_argument("--skip-smote", action="store_true",
                        help="Skip SMOTE resampling")
    parser.add_argument("--random-state", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Verbose logging")

    args = parser.parse_args()

    # Logging
    logger.remove()
    logger.add(
        sys.stdout,
        level="DEBUG" if args.verbose else "INFO",
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
        colorize=True,
    )

    start_time = time.time()

    print(f"\n{'=' * 70}")
    print("🎓 FINANCIAL FRAUD DETECTION - TRAIN ALL MODELS")
    print(f"{'=' * 70}")
    print(f"📅 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    # Input file
    input_file = Path(args.input) if args.input else FRAUD_FEATURES
    if not input_file.exists():
        print(f"❌ Not found: {input_file}")
        print(f"Run first: python scripts/run_feature_engineering.py\n")
        return 1

    # Load
    logger.info(f"📥 Loading: {input_file.name}")
    if args.sample_size:
        df = pd.read_csv(input_file, nrows=args.sample_size)
    else:
        df = pd.read_csv(input_file)
    logger.info(f"✅ Loaded: {len(df):,} rows × {df.shape[1]} columns")

    # Train
    trainer = ModelTrainer(
        apply_smote=not args.skip_smote,
        random_state=args.random_state,
        verbose=args.verbose,
    )

    X, y = trainer.prepare_data(df)
    splits = trainer.split_data(X, y)
    trainer.save_splits(splits)

    # SMOTE
    if not args.skip_smote:
        X_res, y_res = trainer.apply_smote_resampling(splits["X_train"], splits["y_train"])
        splits["X_train"] = X_res
        splits["y_train"] = y_res

    # Train all
    trainer.train_all(splits)

    # Best model
    best_name, best_model, best_metrics = trainer.get_best_model()

    if best_name is None:
        logger.error("❌ No models trained!")
        return 1

    # Compare
    print(f"\n{'=' * 70}")
    print("🏆 MODEL COMPARISON")
    print(f"{'=' * 70}")
    results_df = pd.DataFrame(trainer.results).T.sort_values("roc_auc", ascending=False)
    print(results_df.to_string())

    print(f"\n🏆 BEST: {best_name}")
    print(f"   ROC-AUC:   {best_metrics['roc_auc']:.4f}")
    print(f"   F1:        {best_metrics['f1_score']:.4f}")
    print(f"   Precision: {best_metrics['precision']:.4f}")
    print(f"   Recall:    {best_metrics['recall']:.4f}")

    # Save
    trainer.save_artifacts(best_name, best_model, splits["X_train"], splits["y_train"])

    # Summary
    elapsed = time.time() - start_time
    print(f"\n{'=' * 70}")
    print(f"✅ COMPLETED IN {elapsed:.2f}s ({elapsed/60:.2f} min)")
    print(f"{'=' * 70}")
    print(f"\n📁 FILES CREATED:")
    print(f"   ✅ {TRAIN_DATA.relative_to(PROJECT_ROOT)}")
    print(f"   ✅ {VALIDATION_DATA.relative_to(PROJECT_ROOT)}")
    print(f"   ✅ {TEST_DATA.relative_to(PROJECT_ROOT)}")
    print(f"   ✅ {MODEL_FILE.relative_to(PROJECT_ROOT)}")
    print(f"   ✅ {PREPROCESSOR_FILE.relative_to(PROJECT_ROOT)}")
    print(f"   ✅ {METADATA_FILE.relative_to(PROJECT_ROOT)}")
    print(f"   ✅ {PERFORMANCE_FILE.relative_to(PROJECT_ROOT)}")
   


    return 0


if __name__ == "__main__":
    sys.exit(main())
