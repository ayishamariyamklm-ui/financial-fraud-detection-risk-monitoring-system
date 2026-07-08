"""Main Streamlit app."""

import sys
from pathlib import Path
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from frontend.components.layout import (
    setup_page,
    apply_css,
    render_header,
    render_sidebar_info,
    show_api_status,
    render_footer,
)
from frontend.services.dashboard_data_loader import (
    load_model_metadata,
    load_model_performance,
)

setup_page(title="Fraud Detection Home", icon="🛡️")
apply_css()

render_header(
    "Financial Fraud Detection System", "🛡️ Real-time ML-powered fraud detection"
)

col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("""
    ## 👋 Welcome

    This system uses **machine learning** to detect fraud in real-time:
    - ⚡ Instant predictions (<100ms)
    - 🔍 SHAP explanations
    - 📊 Interactive analytics
    - 🚨 Risk-based alerts

    ### 🗂️ Pages (sidebar)
    | Page | Purpose |
    |------|---------|
    | 📊 Executive Overview | KPIs & metrics |
    | 🚨 Fraud Dashboard | Analytics |
    | 🎯 Risk Predictor | Real-time prediction |
    | 📈 Model Performance | ML metrics |
    | 🔍 Fraud Patterns | Deep insights |
    | 🔧 System Monitoring | Health |
    """)

with col2:
    st.markdown("### 🎯 Quick Stats")
    perf = load_model_performance()
    meta = load_model_metadata()
    if perf:
        m = perf.get("best_metrics", {})
        st.metric("Model", meta.get("model_name", "N/A"))
        st.metric("ROC-AUC", f"{m.get('roc_auc', 0):.4f}")
        st.metric("F1 Score", f"{m.get('f1_score', 0):.4f}")
    else:
        st.info("📝 No model data yet.\nRun `train_all_models.py`")

st.sidebar.title("🛡️ Fraud Detection")
show_api_status()
render_sidebar_info()
render_footer()
