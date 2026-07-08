"""Data Drift Detection."""

import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = PROJECT_ROOT / "monitoring" / "drift_detection" / "drift_report.md"


class DataDriftDetector:
    def __init__(self, reference: pd.DataFrame, p_value_threshold: float = 0.05, psi_threshold: float = 0.2):
        self.reference = reference
        self.p_threshold = p_value_threshold
        self.psi_threshold = psi_threshold

    def ks_test(self, ref: np.ndarray, cur: np.ndarray) -> Tuple[float, float]:
        try:
            stat, p = stats.ks_2samp(ref, cur)
            return float(stat), float(p)  # type: ignore
        except: return 0.0, 1.0

    def calculate_psi(self, ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
        try:
            _, edges = np.histogram(ref, bins=bins)
            rh, _ = np.histogram(ref, bins=edges)
            ch, _ = np.histogram(cur, bins=edges)
            rp = rh / (len(ref) + 1e-10)
            cp = ch / (len(cur) + 1e-10)
            rp = np.where(rp == 0, 0.0001, rp)
            cp = np.where(cp == 0, 0.0001, cp)
            return float(np.sum((cp - rp) * np.log(cp / rp)))
        except: return 0.0

    def detect_feature_drift(self, current: pd.DataFrame, feature: str) -> Dict[str, Any]:
        if feature not in self.reference.columns or feature not in current.columns:
            return {"error": f"'{feature}' not found"}

        ref = self.reference[feature].dropna()
        cur = current[feature].dropna()

        is_numeric = pd.api.types.is_numeric_dtype(ref)

        result = {"feature": feature, "type": "numeric" if is_numeric else "categorical", "ref_size": len(ref), "cur_size": len(cur)}

        if is_numeric:
            ref_arr = np.asarray(ref)
            cur_arr = np.asarray(cur)
            ks_stat, ks_p = self.ks_test(ref_arr, cur_arr)
            psi = self.calculate_psi(ref_arr, cur_arr)
            result.update({"ks_stat": round(ks_stat, 4), "ks_p": round(ks_p, 4), "psi": round(psi, 4),
                          "is_drifted": ks_p < self.p_threshold or psi > self.psi_threshold,
                          "ref_mean": round(float(ref.mean()), 4), "cur_mean": round(float(cur.mean()), 4)})
        else:
            try:
                ref_c = pd.Series(ref).value_counts()
                cur_c = pd.Series(cur).value_counts()
                cats = list(set(ref_c.index) | set(cur_c.index))
                rf = np.array([ref_c.get(c, 1) for c in cats], dtype=float)
                cf = np.array([cur_c.get(c, 1) for c in cats], dtype=float)
                chi2, p_value, _, _ = stats.chi2_contingency(np.vstack([rf, cf]))
                # ensure scalar floats (handles numpy types)
                def _to_float(value: Any) -> float:
                    arr = np.asarray(value)
                    if arr.size == 1:
                        return float(arr.item())
                    return float(arr.ravel()[0])

                chi2_val = _to_float(chi2)
                p_value_val = _to_float(p_value)
                result.update({"chi2": round(chi2_val, 4), "chi2_p": round(p_value_val, 4), "is_drifted": p_value_val < self.p_threshold})
            except:
                result.update({"is_drifted": False})

        return result

    def detect_dataset_drift(self, current: pd.DataFrame, features: Optional[List[str]] = None) -> Dict[str, Any]:
        if features is None: features = list(self.reference.columns)
        logger.info(f"🔍 Checking drift for {len(features)} features")

        results = []
        drifted = 0
        for f in features:
            r = self.detect_feature_drift(current, f)
            if "error" not in r:
                results.append(r)
                if r.get("is_drifted"): drifted += 1

        ratio = drifted / len(results) if results else 0

        return {"timestamp": datetime.utcnow().isoformat(), "total_features": len(results), "drifted_features": drifted,
                "drift_ratio": round(ratio, 4), "is_dataset_drifted": ratio > 0.3, "feature_results": results}


def generate_drift_report(results: Dict, output: Path = REPORT_PATH) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        f.write(f"# 📊 Data Drift Report\n\n**Generated**: {results['timestamp']}\n\n")
        f.write(f"- Features: {results['total_features']}\n- Drifted: {results['drifted_features']}\n")
        f.write(f"- Ratio: {results['drift_ratio']:.2%}\n")
        f.write(f"- Status: {'🚨 DRIFT' if results['is_dataset_drifted'] else '✅ OK'}\n\n")

        for r in results["feature_results"]:
            icon = "🚨" if r.get("is_drifted") else "✅"
            f.write(f"### {icon} `{r['feature']}`\n")
            if r["type"] == "numeric":
                f.write(f"- KS: {r.get('ks_stat', 0)} (p={r.get('ks_p', 0)})\n- PSI: {r.get('psi', 0)}\n\n")
            else:
                f.write(f"- Chi2 p-value: {r.get('chi2_p', 0)}\n\n")

    logger.info(f"✅ Saved: {output}")


if __name__ == "__main__":
    print("🧪 Testing Data Drift Detector\n")

    ref_path = PROJECT_ROOT / "data" / "processed" / "train_data.csv"
    cur_path = PROJECT_ROOT / "data" / "processed" / "test_data.csv"

    if not ref_path.exists() or not cur_path.exists():
        ref_path = PROJECT_ROOT / "data" / "raw" / "Synthetic_Financial_datasets_log.csv"
        if not ref_path.exists():
            print("❌ No data. Run: python scripts/run_data_pipeline.py")
            sys.exit(0)
        df = pd.read_csv(ref_path, nrows=10000)
        ref = df.head(7000)
        cur = df.tail(3000)
    else:
        ref = pd.read_csv(ref_path, nrows=5000)
        cur = pd.read_csv(cur_path, nrows=5000)

    drop = ["nameOrig", "nameDest", "isFlaggedFraud"]
    ref = ref.drop(columns=[c for c in drop if c in ref.columns])
    cur = cur.drop(columns=[c for c in drop if c in cur.columns])

    detector = DataDriftDetector(ref)
    results = detector.detect_dataset_drift(cur)

    print(f"Features: {results['total_features']} | Drifted: {results['drifted_features']} | Ratio: {results['drift_ratio']:.2%}")
    print(f"Status: {'🚨 DRIFT' if results['is_dataset_drifted'] else '✅ OK'}")

    generate_drift_report(results)
