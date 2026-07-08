"""Sidebar filters."""

from typing import Any, Dict, List, Tuple
import pandas as pd
import streamlit as st


def render_all_filters(df: pd.DataFrame) -> Dict[str, Any]:
    st.sidebar.markdown("### 🔍 Filters")
    types = sorted(df["type"].unique().tolist()) if "type" in df.columns else []
    selected_types = st.sidebar.multiselect("🏷️ Type", types, default=types)

    amount_min = float(df["amount"].min()) if "amount" in df.columns else 0
    amount_max = float(df["amount"].max()) if "amount" in df.columns else 0
    amount_range = (
        st.sidebar.slider(
            "💰 Amount",
            amount_min,
            amount_max,
            (amount_min, amount_max),
            format="$%.0f",
        )
        if amount_max > 0
        else (0, 0)
    )

    fraud_filter = st.sidebar.radio("🚨 Show", ["All", "Only Fraud", "Only Normal"])

    return {
        "types": selected_types,
        "amount_range": amount_range,
        "fraud_filter": fraud_filter,
    }


def apply_filters(df, types=None, amount_range=None, fraud_filter="All", **kwargs):
    f = df.copy()
    if types and "type" in f.columns:
        f = f[f["type"].isin(types)]
    if amount_range and "amount" in f.columns:
        f = f[(f["amount"] >= amount_range[0]) & (f["amount"] <= amount_range[1])]
    if fraud_filter != "All" and "isFraud" in f.columns:
        if fraud_filter == "Only Fraud":
            f = f[f["isFraud"] == 1]
        elif fraud_filter == "Only Normal":
            f = f[f["isFraud"] == 0]
    return f
