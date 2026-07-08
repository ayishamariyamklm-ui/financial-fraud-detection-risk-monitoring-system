"""Fraud Pattern Analysis."""

import sys
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from frontend.components.layout import (
    setup_page,
    apply_css,
    render_header,
    render_sidebar_info,
    show_api_status,
    render_footer,
)
from frontend.services.dashboard_data_loader import load_transactions

setup_page(title="Fraud Patterns", icon="🔍")
apply_css()
render_header("Fraud Pattern Analysis", "Deep insights into fraud", "🔍")

st.sidebar.title("🔍 Controls")
sample = st.sidebar.selectbox("📥 Sample", [50000, 100000, 500000], index=1)
show_api_status()
render_sidebar_info()

with st.spinner("Loading..."):
    df = load_transactions(sample)

if df is None:
    st.error("❌ Dataset not found")
    render_footer()
    st.stop()

fraud = df[df["isFraud"] == 1]
normal = df[df["isFraud"] == 0]

st.markdown("## 📊 Overview")
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.metric("Total Frauds", f"{len(fraud):,}")
with c2:
    st.metric("Fraud Rate", f"{len(fraud)/len(df)*100:.4f}%")
with c3:
    st.metric(
        "Avg Fraud $", f"${fraud['amount'].mean():,.2f}" if len(fraud) > 0 else "$0"
    )
with c4:
    st.metric(
        "Max Fraud $", f"${fraud['amount'].max():,.2f}" if len(fraud) > 0 else "$0"
    )

st.markdown("---\n## 🏷️ By Type")
c1, c2 = st.columns(2)
with c1:
    ft = fraud["type"].value_counts()
    st.plotly_chart(
        px.pie(values=ft.values, names=ft.index, title="Fraud by Type", hole=0.4),
        use_container_width=True,
    )
with c2:
    total_by_type = df.groupby("type").size()
    fraud_by_type = fraud.groupby("type").size()
    rate = (fraud_by_type / total_by_type * 100).fillna(0).sort_values(ascending=False)
    st.plotly_chart(
        px.bar(
            x=rate.index,
            y=rate.values,
            title="Fraud Rate by Type (%)",
            color=rate.values,
            color_continuous_scale="Reds",
        ),
        use_container_width=True,
    )

st.markdown("---\n## 💵 Balance Patterns")
c1, c2 = st.columns(2)
with c1:
    if len(fraud) > 0:
        zero = (fraud["newbalanceOrig"] == 0).sum()
        non = len(fraud) - zero
        st.plotly_chart(
            px.pie(
                values=[zero, non],
                names=[f"Zero ({zero})", f"Non-Zero ({non})"],
                title="Sender Ended with $0?",
                hole=0.4,
            ),
            use_container_width=True,
        )
with c2:
    if len(fraud) > 0:
        match = (fraud["amount"] == fraud["oldbalanceOrg"]).sum()
        diff = len(fraud) - match
        st.plotly_chart(
            px.pie(
                values=[match, diff],
                names=[f"Match ({match})", f"Diff ({diff})"],
                title="Amount = Balance?",
                hole=0.4,
            ),
            use_container_width=True,
        )

st.markdown("---\n## 💡 Key Insights")
with st.expander("📌 Patterns", expanded=True):
    st.markdown(f"""
    1. **Type**: Fraud in `TRANSFER` and `CASH_OUT` only
    2. **Balance**: Fraudsters drain accounts to $0
    3. **Amount**: Often matches exact balance
    4. **Chain**: TRANSFER → CASH_OUT pattern
    """)

render_footer()
