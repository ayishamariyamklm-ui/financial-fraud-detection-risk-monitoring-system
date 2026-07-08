"""Fraud Detection Dashboard."""

import sys
from pathlib import Path
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from frontend.components.charts import plot_fraud_by_type, plot_amount_distribution
from frontend.components.filters import apply_filters, render_all_filters
from frontend.components.layout import (
    setup_page,
    apply_css,
    render_header,
    render_sidebar_info,
    show_api_status,
    render_footer,
)
from frontend.components.metrics_cards import render_fraud_summary
from frontend.services.dashboard_data_loader import compute_stats, load_transactions

setup_page(title="Fraud Dashboard", icon="🚨")
apply_css()
render_header("Fraud Detection Dashboard", "Interactive analytics", "🚨")

st.sidebar.title("🚨 Controls")
sample = st.sidebar.selectbox("📥 Sample", [10000, 50000, 100000, 500000], index=1)

with st.spinner("Loading..."):
    df = load_transactions(sample)

if df is None:
    st.error("❌ Dataset not found")
    render_footer()
    st.stop()

filters = render_all_filters(df)
filtered = apply_filters(df, **filters)
show_api_status()
render_sidebar_info()

st.markdown(f"### 📊 Analytics ({len(filtered):,} shown)")
render_fraud_summary(compute_stats(filtered))

st.markdown("---")
c1, c2 = st.columns(2)
with c1:
    st.plotly_chart(plot_fraud_by_type(filtered), use_container_width=True)
with c2:
    st.plotly_chart(plot_amount_distribution(filtered), use_container_width=True)

st.markdown("---\n### 🚨 Top Fraud Transactions")
fraud = (
    filtered[filtered["isFraud"] == 1].nlargest(20, "amount")
    if "isFraud" in filtered.columns
    else filtered.head(0)
)
if not fraud.empty:
    display_cols = [
        c
        for c in ["step", "type", "amount", "nameOrig", "nameDest"]
        if c in fraud.columns
    ]
    st.dataframe(fraud[display_cols], use_container_width=True, hide_index=True)
else:
    st.info("No fraud in filtered data")

st.markdown("---\n### 📥 Export")
csv = filtered.to_csv(index=False).encode("utf-8")
st.download_button("📥 Download Filtered CSV", csv, "filtered.csv", "text/csv")

render_footer()
