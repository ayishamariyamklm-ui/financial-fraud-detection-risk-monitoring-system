"""Data loading for dashboard."""

import json
from pathlib import Path
from typing import Any, Dict, Optional
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"


@st.cache_data(ttl=3600, show_spinner="Loading data...")
def load_transactions(sample_size: Optional[int] = 50000) -> Optional[pd.DataFrame]:
    csv = DATA_DIR / "raw" / "Synthetic_Financial_datasets_log.csv"
    if not csv.exists():
        return None
    try:
        return pd.read_csv(csv, nrows=sample_size)
    except:
        return None


@st.cache_data(ttl=300)
def load_model_metadata() -> Dict:
    p = MODELS_DIR / "model_metadata.json"
    if not p.exists():
        return {}
    try:
        with open(p) as f:
            return json.load(f)
    except:
        return {}


@st.cache_data(ttl=300)
def load_model_performance() -> Dict:
    p = MODELS_DIR / "model_performance.json"
    if not p.exists():
        return {}
    try:
        with open(p) as f:
            return json.load(f)
    except:
        return {}


@st.cache_data(ttl=300)
def load_threshold_config() -> Dict:
    p = MODELS_DIR / "threshold_config.json"
    if not p.exists():
        return {}
    try:
        with open(p) as f:
            return json.load(f)
    except:
        return {}


@st.cache_data(ttl=1800)
def compute_stats(df: pd.DataFrame) -> Dict:
    if df is None or df.empty:
        return {}
    total = len(df)
    fraud = int(df["isFraud"].sum()) if "isFraud" in df.columns else 0
    return {
        "total_transactions": total,
        "fraud_transactions": fraud,
        "normal_transactions": total - fraud,
        "fraud_rate": (fraud / total) * 100 if total > 0 else 0,
        "total_amount": float(df["amount"].sum()) if "amount" in df.columns else 0,
        "avg_amount": float(df["amount"].mean()) if "amount" in df.columns else 0,
        "fraud_amount": (
            float(df.loc[df["isFraud"] == 1, "amount"].sum())
            if "isFraud" in df.columns
            else 0
        ),
    }


@st.cache_data(ttl=1800)
def get_fraud_by_type(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or "type" not in df.columns:
        return pd.DataFrame()
    g = (
        df.groupby("type")
        .agg(
            total=("isFraud", "count"),
            fraud=("isFraud", "sum"),
            avg_amount=("amount", "mean"),
            total_amount=("amount", "sum"),
        )
        .reset_index()
    )
    g["fraud_rate"] = (g["fraud"] / g["total"]) * 100
    return g
