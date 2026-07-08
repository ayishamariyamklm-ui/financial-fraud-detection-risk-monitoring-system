"""Executive Overview."""

import sys
from pathlib import Path
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from frontend.components.charts import plot_class_distribution, plot_fraud_by_type, plot_amount_distribution
from frontend.components.layout import setup_page, apply_css, render_header, render_sidebar_info, show_api_status, render_footer
from frontend.components.metrics_cards import render_fraud_summary
from frontend.services.dashboard_data_loader import compute_stats, get_fraud_by_type, load_model_performance, load_transactions

setup_page(title="Executive Overview", icon="📊")
apply_css()
render_header("Executive Overview", "High-level KPIs", "📊")

st.sidebar.title("📊 Controls")
sample = st.sidebar.selectbox("📥 Sample Size", [10000, 50000, 100000, 500000], index=1)
show_api_status()
render_sidebar_info()

with st.spinner("Loading..."):
    df = load_transactions(sample)

if df is None:
    st.warning("⚠️ Dataset not found!\nPlace `Synthetic_Financial_datasets_log.csv` in `data/raw/`")
    render_footer()
    st.stop()

st.markdown("## 📈 KPIs")
render_fraud_summary(compute_stats(df))

st.markdown("---\n## 📊 Analytics")
c1, c2 = st.columns(2)
with c1: st.plotly_chart(plot_class_distribution(df), use_container_width=True)
with c2: st.plotly_chart(plot_fraud_by_type(df), use_container_width=True)

st.plotly_chart(plot_amount_distribution(df), use_container_width=True)

st.markdown("---\n## 📋 Fraud by Type")
fbt = get_fraud_by_type(df)
if not fbt.empty: st.dataframe(fbt, use_container_width=True, hide_index=True)

render_footer()
