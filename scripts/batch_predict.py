"""
Financial Fraud Detection - Batch Prediction Runner

Usage:
    python scripts/batch_predict.py --input data/sample/sample_fraud_transactions.csv
    python scripts/batch_predict.py --input tx.csv --output results.csv
    python scripts/batch_predict.py --input tx.csv --threshold 0.7
    python scripts/batch_predict.py --input tx.csv --summary-only
"""

import argparse
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import pandas as pd
from loguru import logger

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "ml-pipeline"))

warnings.filterwarnings("ignore")


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch fraud prediction")
    parser.add_argument("--input", "-i", type=str, required=True, help="Input CSV")
    parser.add_argument("--output", "-o", type=str, default=None, help="Output path")
    parser.add_argument("--format", "-f", choices=["csv", "json"], default="csv")
    parser.add_argument("--threshold", "-t", type=float, default=None)
    parser.add_argument("--batch-size", "-b", type=int, default=1000)
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    logger.remove()
    logger.add(sys.stdout, level="DEBUG" if args.verbose else "INFO",
               format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | <level>{message}</level>", colorize=True)

    print(f"\n{'='*70}\n🔮 BATCH FRAUD PREDICTION\n{'='*70}")

    # Validate input
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"❌ Not found: {input_path}")
        return 1

    # Load data
    logger.info(f"📥 Loading: {input_path}")
    try:
        df = pd.read_csv(input_path)
    except Exception as e:
        logger.error(f"❌ Failed: {e}")
        return 1

    logger.info(f"📊 Loaded: {len(df):,} rows × {df.shape[1]} columns")

    # Predict
    try:
        from ml_pipeline.inference.batch_predict import BatchPredictor

        predictor = BatchPredictor(batch_size=args.batch_size)
        results = predictor.predict(
            df=df, include_input=True, include_risk=True,
            show_progress=True, custom_threshold=args.threshold,
        )
    except Exception as e:
        logger.error(f"❌ Prediction failed: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1

    # Summary
    summary = predictor.get_summary(results)
    print(f"\n{'='*70}\n📊 SUMMARY\n{'='*70}")
    for k, v in summary.items():
        if isinstance(v, dict):
            print(f"  {k}:")
            for kk, vv in v.items():
                print(f"    {kk}: {vv}")
        elif isinstance(v, float):
            print(f"  {k}: {v:,.4f}")
        else:
            print(f"  {k}: {v:,}" if isinstance(v, int) else f"  {k}: {v}")

    # Save
    if not args.summary_only:
        try:
            output_path = predictor.save_results(
                results=results, output_path=args.output, format=args.format,
            )
            print(f"\n✅ Saved: {output_path}")
            print(f"📊 Format: {args.format.upper()}")
        except Exception as e:
            logger.error(f"❌ Save failed: {e}")
            return 1

    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
