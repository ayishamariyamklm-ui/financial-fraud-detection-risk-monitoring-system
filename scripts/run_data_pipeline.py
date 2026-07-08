"""
Financial Fraud Detection - Data Pipeline Runner

Orchestrates the complete data pipeline:
1. Load raw data from data/raw/
2. Validate data quality
3. Clean data
4. Save interim data to data/interim/
5. Split into train/validation/test
6. Save to data/processed/
7. Create sample files in data/sample/

Usage:
    python scripts/run_data_pipeline.py
    python scripts/run_data_pipeline.py --sample-size 100000
    python scripts/run_data_pipeline.py --skip-validation
    python scripts/run_data_pipeline.py --verbose

Files Created :
    data/interim/sampled_transactions.csv
    data/interim/cleaned_transactions_interim.csv
    data/processed/cleaned_transactions.csv
    data/processed/train_data.csv
    data/processed/validation_data.csv
    data/processed/test_data.csv
    data/sample/sample_fraud_transactions.csv
    data/sample/sample_normal_transactions.csv
    data/sample/sample_prediction_input.json
"""

import argparse
import json
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
from loguru import logger


# ============================================================
# PATH SETUP
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "ml-pipeline"))

try:
    from data.data_loader import DataLoader
    from data.data_cleaning import DataCleaner
    from data.data_validation import DataValidator
    from data.train_test_split import DataSplitter
except ImportError as e:
    print(f"❌ Import failed: {e}")
    print("Ensure ml-pipeline/data/ modules exist.")
    sys.exit(1)

warnings.filterwarnings("ignore")


# ============================================================
# PATHS (Per YOUR GitHub Structure)
# ============================================================
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
SAMPLE_DIR = DATA_DIR / "sample"

RAW_DATASET = RAW_DIR / "Synthetic_Financial_datasets_log.csv"

SAMPLED_TRANSACTIONS = INTERIM_DIR / "sampled_transactions.csv"
CLEANED_INTERIM = INTERIM_DIR / "cleaned_transactions_interim.csv"

CLEANED_TRANSACTIONS = PROCESSED_DIR / "cleaned_transactions.csv"
TRAIN_DATA = PROCESSED_DIR / "train_data.csv"
VALIDATION_DATA = PROCESSED_DIR / "validation_data.csv"
TEST_DATA = PROCESSED_DIR / "test_data.csv"

SAMPLE_FRAUD = SAMPLE_DIR / "sample_fraud_transactions.csv"
SAMPLE_NORMAL = SAMPLE_DIR / "sample_normal_transactions.csv"
SAMPLE_PREDICTION_INPUT = SAMPLE_DIR / "sample_prediction_input.json"


# ============================================================
# PIPELINE STATISTICS
# ============================================================
class PipelineStats:
    """Track pipeline execution statistics."""

    def __init__(self):
        self.start_time = time.time()
        self.stages: Dict[str, Dict[str, Any]] = {}
        self.errors: list = []

    def start_stage(self, name: str) -> None:
        self.stages[name] = {"start": time.time(), "status": "running"}

    def end_stage(self, name: str, rows_before: int = 0,
                  rows_after: int = 0, details: Optional[Dict] = None) -> None:
        if name not in self.stages:
            return
        elapsed = time.time() - self.stages[name]["start"]
        self.stages[name].update({
            "status": "success",
            "duration_seconds": round(elapsed, 2),
            "rows_before": rows_before,
            "rows_after": rows_after,
            "rows_change": rows_after - rows_before,
            "details": details or {},
        })

    def add_error(self, stage: str, error: str) -> None:
        self.errors.append({"stage": stage, "error": error})
        if stage in self.stages:
            self.stages[stage]["status"] = "failed"

    def print_summary(self) -> None:
        total = time.time() - self.start_time
        print(f"\n{'=' * 70}")
        print(f"📊 PIPELINE SUMMARY")
        print(f"{'=' * 70}")
        print(f"  ⏱️  Duration: {total:.2f}s ({total/60:.2f} min)")
        print(f"  ✅ Completed: {sum(1 for s in self.stages.values() if s.get('status')=='success')}")
        print(f"  ❌ Failed: {sum(1 for s in self.stages.values() if s.get('status')=='failed')}")
        print(f"  ⚠️  Errors: {len(self.errors)}")

        for name, info in self.stages.items():
            icon = "✅" if info["status"] == "success" else "❌"
            dur = info.get("duration_seconds", 0)
            print(f"\n  {icon} {name}")
            print(f"     Duration: {dur}s")
            if "rows_before" in info and "rows_after" in info:
                print(f"     Rows: {info['rows_before']:,} → {info['rows_after']:,} ({info['rows_change']:+,})")

        if self.errors:
            print(f"\n  ❌ ERRORS:")
            for e in self.errors:
                print(f"     [{e['stage']}] {e['error']}")


# ============================================================
# PIPELINE RUNNER
# ============================================================
class DataPipelineRunner:
    """Runs the complete data pipeline."""

    def __init__(
        self,
        sample_size: Optional[int] = None,
        test_size: float = 0.15,
        validation_size: float = 0.15,
        skip_validation: bool = False,
        skip_cleaning: bool = False,
        random_state: int = 42,
        verbose: bool = False,
    ):
        self.sample_size = sample_size
        self.test_size = test_size
        self.validation_size = validation_size
        self.skip_validation = skip_validation
        self.skip_cleaning = skip_cleaning
        self.random_state = random_state
        self.verbose = verbose

        self.loader = DataLoader()
        self.validator = DataValidator()
        self.cleaner = DataCleaner(
            remove_duplicates=True,
            handle_missing="drop",
            outlier_method="none",
            fix_balance_inconsistencies=True,
        )
        self.splitter = DataSplitter(
            test_size=test_size,
            validation_size=validation_size,
            stratify=True,
            random_state=random_state,
        )
        self.stats = PipelineStats()

        for d in [INTERIM_DIR, PROCESSED_DIR, SAMPLE_DIR]:
            d.mkdir(parents=True, exist_ok=True)

    # ============================================================
    # MAIN RUN
    # ============================================================
    def run(self) -> bool:
        """Run complete pipeline."""
        logger.info("=" * 70)
        logger.info("🚀 STARTING DATA PIPELINE")
        logger.info("=" * 70)
        logger.info(f"⏰ {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info(f"📊 Sample: {self.sample_size or 'ALL'}")

        try:
            # Stage 1: Load
            df = self._load_data()
            if df is None:
                return False

            # Stage 2: Save sampled
            self._save_sampled(df)

            # Stage 3: Validate
            if not self.skip_validation:
                self._validate(df)

            # Stage 4: Clean
            if not self.skip_cleaning:
                df = self._clean(df)
                if df is None:
                    return False

            # Stage 5: Save cleaned interim
            self._save_file(df, CLEANED_INTERIM, "5. Save Cleaned Interim")

            # Stage 6: Save cleaned processed
            self._save_file(df, CLEANED_TRANSACTIONS, "6. Save Cleaned Processed")

            # Stage 7: Split
            splits = self._split(df)
            if splits is None:
                return False

            # Stage 8: Save splits
            self._save_splits(splits)

            # Stage 9: Create samples
            self._create_samples(df)

            logger.info("\n✅ PIPELINE COMPLETED SUCCESSFULLY!")
            return True

        except Exception as e:
            logger.error(f"❌ Pipeline failed: {e}")
            if self.verbose:
                import traceback
                traceback.print_exc()
            return False

    # ============================================================
    # STAGE 1: LOAD
    # ============================================================
    def _load_data(self) -> Optional[pd.DataFrame]:
        stage = "1. Load Raw Data"
        self.stats.start_stage(stage)

        if not RAW_DATASET.exists():
            msg = f"❌ Dataset not found: {RAW_DATASET}"
            logger.error(msg)
            logger.info("Download: https://www.kaggle.com/datasets/sriharshaeedala/financial-fraud-detection-dataset")
            self.stats.add_error(stage, msg)
            return None

        try:
            df = self.loader.load_raw(nrows=self.sample_size)
            self.stats.end_stage(stage, rows_before=0, rows_after=len(df), details={
                "file": RAW_DATASET.name,
                "size_mb": round(RAW_DATASET.stat().st_size / (1024*1024), 2),
                "fraud_rate": round(df["isFraud"].mean() * 100, 4) if "isFraud" in df.columns else 0,
            })
            return df
        except Exception as e:
            self.stats.add_error(stage, str(e))
            return None

    # ============================================================
    # STAGE 2: SAVE SAMPLED
    # ============================================================
    def _save_sampled(self, df: pd.DataFrame) -> None:
        stage = "2. Save Sampled"
        self.stats.start_stage(stage)
        try:
            df.to_csv(SAMPLED_TRANSACTIONS, index=False)
            size_mb = SAMPLED_TRANSACTIONS.stat().st_size / (1024*1024)
            logger.info(f"💾 Saved: {SAMPLED_TRANSACTIONS.name} ({size_mb:.2f} MB)")
            self.stats.end_stage(stage, len(df), len(df), {"file": SAMPLED_TRANSACTIONS.name})
        except Exception as e:
            self.stats.add_error(stage, str(e))

    # ============================================================
    # STAGE 3: VALIDATE
    # ============================================================
    def _validate(self, df: pd.DataFrame) -> bool:
        stage = "3. Validate"
        self.stats.start_stage(stage)
        try:
            result = self.validator.validate(df)
            if self.verbose:
                result.print_report()
            s = result.summary()
            logger.info(f"📊 Passed: {s['passed']}, Failed: {s['failed']}, Warnings: {s['warnings']}")
            self.stats.end_stage(stage, len(df), len(df), s)
            return result.is_valid()
        except Exception as e:
            self.stats.add_error(stage, str(e))
            return False

    # ============================================================
    # STAGE 4: CLEAN
    # ============================================================
    def _clean(self, df: pd.DataFrame) -> Optional[pd.DataFrame]:
        stage = "4. Clean"
        self.stats.start_stage(stage)
        try:
            rows_before = len(df)
            cleaned = self.cleaner.clean(df)
            self.stats.end_stage(stage, rows_before, len(cleaned), self.cleaner.get_stats())
            return cleaned
        except Exception as e:
            self.stats.add_error(stage, str(e))
            return None

    # ============================================================
    # SAVE FILE HELPER
    # ============================================================
    def _save_file(self, df: pd.DataFrame, path: Path, stage_name: str) -> None:
        self.stats.start_stage(stage_name)
        try:
            df.to_csv(path, index=False)
            size_mb = path.stat().st_size / (1024*1024)
            logger.info(f"💾 Saved: {path.name} ({size_mb:.2f} MB)")
            self.stats.end_stage(stage_name, len(df), len(df), {"file": path.name})
        except Exception as e:
            self.stats.add_error(stage_name, str(e))

    # ============================================================
    # STAGE 7: SPLIT
    # ============================================================
    def _split(self, df: pd.DataFrame) -> Optional[Dict[str, pd.DataFrame]]:
        stage = "7. Split Data"
        self.stats.start_stage(stage)
        try:
            splits = self.splitter.split(df, target_col="isFraud")
            self.stats.end_stage(stage, len(df), sum(len(s) for s in splits.values()), {
                "train": len(splits["train"]),
                "validation": len(splits["validation"]),
                "test": len(splits["test"]),
            })
            return splits
        except Exception as e:
            self.stats.add_error(stage, str(e))
            return None

    # ============================================================
    # STAGE 8: SAVE SPLITS
    # ============================================================
    def _save_splits(self, splits: Dict[str, pd.DataFrame]) -> None:
        stage = "8. Save Splits"
        self.stats.start_stage(stage)
        try:
            splits["train"].to_csv(TRAIN_DATA, index=False)
            logger.info(f"   ✅ {TRAIN_DATA.name}: {len(splits['train']):,} rows")

            splits["validation"].to_csv(VALIDATION_DATA, index=False)
            logger.info(f"   ✅ {VALIDATION_DATA.name}: {len(splits['validation']):,} rows")

            splits["test"].to_csv(TEST_DATA, index=False)
            logger.info(f"   ✅ {TEST_DATA.name}: {len(splits['test']):,} rows")

            self.stats.end_stage(stage, sum(len(s) for s in splits.values()),
                                 sum(len(s) for s in splits.values()))
        except Exception as e:
            self.stats.add_error(stage, str(e))

    # ============================================================
    # STAGE 9: CREATE SAMPLES
    # ============================================================
    def _create_samples(self, df: pd.DataFrame) -> None:
        stage = "9. Create Samples"
        self.stats.start_stage(stage)
        try:
            saved = []

            # Fraud samples
            fraud = df[df["isFraud"] == 1].head(100)
            if len(fraud) > 0:
                fraud.to_csv(SAMPLE_FRAUD, index=False)
                logger.info(f"   ✅ {SAMPLE_FRAUD.name}: {len(fraud)} rows")
                saved.append(SAMPLE_FRAUD.name)

            # Normal samples
            normal = df[df["isFraud"] == 0].head(100)
            if len(normal) > 0:
                normal.to_csv(SAMPLE_NORMAL, index=False)
                logger.info(f"   ✅ {SAMPLE_NORMAL.name}: {len(normal)} rows")
                saved.append(SAMPLE_NORMAL.name)

            # Prediction input JSON
            if len(df) > 0:
                row = df.iloc[0].to_dict()
                sample_input = {
                    k: (v.item() if hasattr(v, "item") else v)
                    for k, v in row.items()
                    if k not in ["isFraud", "isFlaggedFraud"]
                }
                with open(SAMPLE_PREDICTION_INPUT, "w", encoding="utf-8") as f:
                    json.dump(sample_input, f, indent=2)
                logger.info(f"   ✅ {SAMPLE_PREDICTION_INPUT.name}")
                saved.append(SAMPLE_PREDICTION_INPUT.name)

            self.stats.end_stage(stage, len(df), len(df), {"files": saved})
        except Exception as e:
            self.stats.add_error(stage, str(e))


# ============================================================
# CLI
# ============================================================
def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Run the data pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/run_data_pipeline.py
  python scripts/run_data_pipeline.py --sample-size 100000
  python scripts/run_data_pipeline.py --skip-validation
  python scripts/run_data_pipeline.py --test-size 0.2 --validation-size 0.2
  python scripts/run_data_pipeline.py --verbose
        """,
    )

    parser.add_argument("--sample-size", "-n", type=int, default=None,
                        help="Rows to load (default: all)")
    parser.add_argument("--test-size", type=float, default=0.15,
                        help="Test proportion (default: 0.15)")
    parser.add_argument("--validation-size", type=float, default=0.15,
                        help="Validation proportion (default: 0.15)")
    parser.add_argument("--skip-validation", action="store_true",
                        help="Skip validation step")
    parser.add_argument("--skip-cleaning", action="store_true",
                        help="Skip cleaning step")
    parser.add_argument("--random-state", type=int, default=42,
                        help="Random seed (default: 42)")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Verbose logging")

    args = parser.parse_args()

    # Configure logging
    logger.remove()
    logger.add(
        sys.stdout,
        level="DEBUG" if args.verbose else "INFO",
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
        colorize=True,
    )

    # Header
    print(f"\n{'=' * 70}")
    print(f"🛡️  FINANCIAL FRAUD DETECTION - DATA PIPELINE")
    print(f"{'=' * 70}")
    print(f"📂 Project: {PROJECT_ROOT}")
    print(f"📥 Dataset: {RAW_DATASET.name}")
    print(f"📅 Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'=' * 70}\n")

    # Validate args
    if args.test_size + args.validation_size >= 1.0:
        logger.error("❌ test_size + validation_size must be < 1.0")
        return 1

    # Check dataset
    if not RAW_DATASET.exists():
        print(f"\n❌ Dataset not found: {RAW_DATASET}")
        print(f"📥 Download: https://www.kaggle.com/datasets/sriharshaeedala/financial-fraud-detection-dataset")
        print(f"📁 Place at: {RAW_DATASET}\n")
        return 1

    # Run pipeline
    runner = DataPipelineRunner(
        sample_size=args.sample_size,
        test_size=args.test_size,
        validation_size=args.validation_size,
        skip_validation=args.skip_validation,
        skip_cleaning=args.skip_cleaning,
        random_state=args.random_state,
        verbose=args.verbose,
    )

    success = runner.run()

    # Print summary
    runner.stats.print_summary()

    # Print files created
    print(f"\n{'=' * 70}")
    print(f"📁 FILES CREATED")
    print(f"{'=' * 70}")

    file_groups = {
        "Interim": [SAMPLED_TRANSACTIONS, CLEANED_INTERIM],
        "Processed": [CLEANED_TRANSACTIONS, TRAIN_DATA, VALIDATION_DATA, TEST_DATA],
        "Sample": [SAMPLE_FRAUD, SAMPLE_NORMAL, SAMPLE_PREDICTION_INPUT],
    }

    for category, files in file_groups.items():
        print(f"\n📂 {category}:")
        for f in files:
            if f.exists():
                size = f.stat().st_size
                size_str = f"{size/(1024*1024):.2f} MB" if size > 1024*1024 else f"{size/1024:.2f} KB"
                print(f"   ✅ {f.relative_to(PROJECT_ROOT)} ({size_str})")
            else:
                print(f"   ⚠️  {f.relative_to(PROJECT_ROOT)} (not created)")

    # Final message
    print(f"\n{'=' * 70}")
    if success:
        print("🎉 PIPELINE COMPLETED SUCCESSFULLY!")
    
    else:
        print("❌ PIPELINE FAILED")
        return 1
    print(f"{'=' * 70}\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
