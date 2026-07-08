"""Prediction utilities for dashboard."""

from typing import Any, Dict, List, Optional
import pandas as pd
import streamlit as st
from frontend.services.api_client import get_api_client


def make_prediction(tx: Dict, explain: bool = False) -> Optional[Dict]:
    return get_api_client().predict(tx, explain)


def make_batch_predictions(txs: List[Dict], explain: bool = False) -> Optional[Dict]:
    return get_api_client().predict_batch(txs, explain)


def format_prediction(pred: Dict) -> Dict[str, str]:
    risk = pred.get("risk_level", "UNKNOWN")
    icons = {"LOW": "✅", "MEDIUM": "⚠️", "HIGH": "🚨", "CRITICAL": "🛑"}
    colors = {
        "LOW": "#28a745",
        "MEDIUM": "#ffc107",
        "HIGH": "#fd7e14",
        "CRITICAL": "#dc3545",
    }
    return {
        "icon": icons.get(risk, "❓"),
        "color": colors.get(risk, "#6c757d"),
        "risk_level": risk,
        "verdict": "🚨 FRAUD" if pred.get("is_fraud") else "✅ NORMAL",
        "probability": f"{pred.get('fraud_probability', 0):.2%}",
        "risk_score": f"{pred.get('risk_score', 0):.1f}/100",
        "recommendation": pred.get("recommendation", "N/A"),
    }


def dataframe_to_transactions(df: pd.DataFrame) -> List[Dict]:
    required = [
        "step",
        "type",
        "amount",
        "nameOrig",
        "oldbalanceOrg",
        "newbalanceOrig",
        "nameDest",
        "oldbalanceDest",
        "newbalanceDest",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        st.error(f"❌ Missing: {missing}")
        return []
    return [
        {
            k: (
                int(row[k])
                if k == "step"
                else (
                    float(row[k])
                    if k != "type" and k != "nameOrig" and k != "nameDest"
                    else str(row[k])
                )
            )
            for k in required
        }
        for _, row in df.iterrows()
    ]
