"""Data validation module for Financial Fraud Detection.

Validates schema, data quality, business rules, consistency.
"""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from loguru import logger


EXPECTED_COLUMNS = [
    "step", "type", "amount", "nameOrig", "oldbalanceOrg",
    "newbalanceOrig", "nameDest", "oldbalanceDest",
    "newbalanceDest", "isFraud", "isFlaggedFraud",
]

EXPECTED_DTYPES = {
    "step": "int64", "type": "object", "amount": "float64",
    "nameOrig": "object", "oldbalanceOrg": "float64",
    "newbalanceOrig": "float64", "nameDest": "object",
    "oldbalanceDest": "float64", "newbalanceDest": "float64",
    "isFraud": "int64", "isFlaggedFraud": "int64",
}

VALID_TX_TYPES = {"CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"}


class ValidationResult:
    """Container for validation results."""

    def __init__(self):
        self.passed: List[Dict[str, Any]] = []
        self.failed: List[Dict[str, Any]] = []
        self.warnings: List[Dict[str, Any]] = []

    def add_check(self, name: str, passed: bool, message: str,
                  severity: str = "error", details: Optional[Dict] = None) -> None:
        entry = {"name": name, "passed": passed, "message": message,
                 "severity": severity, "details": details or {}}
        if passed:
            self.passed.append(entry)
        elif severity == "warning":
            self.warnings.append(entry)
        else:
            self.failed.append(entry)

    def is_valid(self) -> bool:
        return len(self.failed) == 0

    def summary(self) -> Dict[str, int]:
        return {"total": len(self.passed) + len(self.failed) + len(self.warnings),
                "passed": len(self.passed), "failed": len(self.failed),
                "warnings": len(self.warnings), "is_valid": self.is_valid()}

    def print_report(self) -> None:
        s = self.summary()
        print(f"\n{'=' * 70}")
        print(f"📋 VALIDATION REPORT")
        print(f"{'=' * 70}")
        print(f"  ✅ Passed: {s['passed']} | ❌ Failed: {s['failed']} | ⚠️  Warnings: {s['warnings']}")
        print(f"  Status: {'VALID' if s['is_valid'] else 'INVALID'}")

        if self.failed:
            print(f"\n❌ FAILED:")
            for c in self.failed:
                print(f"   • {c['name']}: {c['message']}")

        if self.warnings:
            print(f"\n⚠️  WARNINGS:")
            for c in self.warnings:
                print(f"   • {c['name']}: {c['message']}")


class DataValidator:
    """Comprehensive data validator."""

    def __init__(self, check_schema: bool = True, check_quality: bool = True,
                 check_business_rules: bool = True, check_consistency: bool = True):
        self.check_schema = check_schema
        self.check_quality = check_quality
        self.check_business_rules = check_business_rules
        self.check_consistency = check_consistency

    def validate(self, df: pd.DataFrame) -> ValidationResult:
        logger.info("🔍 Starting validation...")
        result = ValidationResult()

        if self.check_schema:
            self._validate_schema(df, result)
        if self.check_quality:
            self._validate_quality(df, result)
        if self.check_business_rules:
            self._validate_business_rules(df, result)
        if self.check_consistency:
            self._validate_consistency(df, result)

        s = result.summary()
        logger.info(f"✅ Validation: {s['passed']} passed, {s['failed']} failed, {s['warnings']} warnings")
        return result

    def _validate_schema(self, df: pd.DataFrame, result: ValidationResult) -> None:
        logger.info("🔍 Validating schema...")
        missing = set(EXPECTED_COLUMNS) - set(df.columns)
        if not missing:
            result.add_check("columns_present", True, f"All {len(EXPECTED_COLUMNS)} columns present")
        else:
            result.add_check("columns_present", False, f"Missing: {missing}")

        for col, expected in EXPECTED_DTYPES.items():
            if col not in df.columns:
                continue
            actual = str(df[col].dtype)
            result.add_check(f"dtype_{col}", actual == expected,
                             f"{col}: {actual}" + ("" if actual == expected else f" (expected {expected})"),
                             severity="warning")

    def _validate_quality(self, df: pd.DataFrame, result: ValidationResult) -> None:
        logger.info("🔍 Validating quality...")
        missing = df.isnull().sum().sum()
        result.add_check("no_missing", missing == 0,
                         "No missing values" if missing == 0 else f"{missing:,} missing",
                         severity="warning")

        dups = df.duplicated().sum()
        result.add_check("no_duplicates", dups == 0,
                         "No duplicates" if dups == 0 else f"{dups:,} duplicates",
                         severity="warning")

        result.add_check("has_data", len(df) > 0,
                         f"{len(df):,} rows" if len(df) > 0 else "Empty DataFrame")

    def _validate_business_rules(self, df: pd.DataFrame, result: ValidationResult) -> None:
        logger.info("🔍 Validating business rules...")

        if "amount" in df.columns:
            neg = (df["amount"] < 0).sum()
            result.add_check("positive_amounts", neg == 0,
                             "All amounts non-negative" if neg == 0 else f"{neg:,} negative")

        if "type" in df.columns:
            invalid = set(df["type"].unique()) - VALID_TX_TYPES
            result.add_check("valid_types", not invalid,
                             f"Valid types" if not invalid else f"Invalid: {invalid}")

        if "isFraud" in df.columns:
            invalid = (~df["isFraud"].isin([0, 1])).sum()
            result.add_check("binary_isFraud", invalid == 0,
                             "isFraud is binary" if invalid == 0 else f"{invalid:,} non-binary")

            fraud_rate = df["isFraud"].mean() * 100
            result.add_check("fraud_rate", 0.01 < fraud_rate < 10,
                             f"Fraud rate: {fraud_rate:.4f}%", severity="warning")

    def _validate_consistency(self, df: pd.DataFrame, result: ValidationResult) -> None:
        logger.info("🔍 Validating consistency...")
        required = ["amount", "oldbalanceOrg", "newbalanceOrig"]
        if not all(c in df.columns for c in required):
            return

        expected = (df["oldbalanceOrg"] - df["amount"]).clip(lower=0)
        discrepancy = np.abs(df["newbalanceOrig"] - expected)
        inconsistent = (discrepancy > 0.01).sum()
        pct = inconsistent / len(df) * 100

        result.add_check("balance_consistency", pct < 5,
                         f"{inconsistent:,} ({pct:.2f}%) inconsistencies",
                         severity="warning" if pct < 5 else "error")


def validate_data(df: pd.DataFrame) -> ValidationResult:
    return DataValidator().validate(df)


def check_schema(df: pd.DataFrame) -> bool:
    v = DataValidator(check_schema=True, check_quality=False,
                      check_business_rules=False, check_consistency=False)
    return v.validate(df).is_valid()


def check_data_quality(df: pd.DataFrame) -> Dict[str, Any]:
    return {
        "total_rows": len(df), "total_columns": df.shape[1],
        "missing_values": int(df.isnull().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
        "fraud_rate": float(df["isFraud"].mean() * 100) if "isFraud" in df.columns else None,
    }


if __name__ == "__main__":
    print("🧪 Testing Data Validator\n")
    import importlib.util
    from pathlib import Path

    # Try to load local data_loader.py reliably regardless of package import issues
    loader_path = Path(__file__).resolve().parent / "data_loader.py"
    if loader_path.exists():
        spec = importlib.util.spec_from_file_location("data_loader", str(loader_path))
        assert spec is not None, "Failed to load module spec for data_loader"
        mod = importlib.util.module_from_spec(spec)
        loader = spec.loader
        assert loader is not None, "Failed to load module loader for data_loader"
        loader.exec_module(mod)  # type: ignore
        load_raw_data = getattr(mod, "load_raw_data")
        df = load_raw_data(nrows=10000)
    else:
        # Fall back to package import if file not present. Use importlib to
        # dynamically import the module; if package import fails, prepend the
        # project root to sys.path and retry.
        try:
            import importlib
            load_raw_data = importlib.import_module("ml_pipeline.data.data_loader").load_raw_data
        except Exception:
            import sys
            sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
            import importlib
            load_raw_data = importlib.import_module("ml_pipeline.data.data_loader").load_raw_data

        df = load_raw_data(nrows=10000)
    result = DataValidator().validate(df)
    result.print_report()
