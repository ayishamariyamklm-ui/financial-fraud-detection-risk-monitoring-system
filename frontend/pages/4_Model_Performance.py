"""Model Performance."""

import sys
from pathlib import Path
import pandas as pd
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
from frontend.components.metrics_cards import render_model_metrics
from frontend.services.dashboard_data_loader import (
    load_model_metadata,
    load_model_performance,
    load_threshold_config,
)

setup_page(title="Model Performance", icon="📈")
apply_css()
render_header("Model Performance", "ML model metrics", "📈")
show_api_status()
render_sidebar_info()

perf = load_model_performance()
meta = load_model_metadata()
tc = load_threshold_config()

if not perf:
    st.warning("⚠️ No performance data.\nRun: `python scripts/train_all_models.py`")
    render_footer()
    st.stop()

st.markdown("## 🤖 Model Info")
c1, c2, c3 = st.columns(3)
with c1:
    st.metric("Model", meta.get("model_name", "N/A"))
with c2:
    st.metric("Version", meta.get("version", "N/A"))
with c3:
    st.metric("Type", meta.get("model_type", "N/A"))

st.markdown("---\n## 📊 Metrics")
render_model_metrics(perf)

st.markdown("---\n## 🏆 Comparison")
all_models = perf.get("all_models", [])
if all_models:
    df = pd.DataFrame(all_models)
    cols = [
        c
        for c in ["model", "roc_auc", "f1_score", "precision", "recall"]
        if c in df.columns
    ]
    st.dataframe(df[cols], use_container_width=True, hide_index=True)
    st.success(f"🏆 Best: {perf.get('best_model', 'N/A')}")

st.markdown("---\n## 🎯 Threshold")
c1, c2 = st.columns(2)
with c1:
    st.metric("Optimal", f"{tc.get('optimal_threshold', 0.5):.4f}")
    st.metric("Default", f"{tc.get('default_threshold', 0.5):.4f}")
with c2:
    bands = tc.get("risk_bands", {})
    if bands:
        for level, band in bands.items():
            st.markdown(f"- **{level.upper()}**: `{band[0]}` to `{band[1]}`")

st.markdown("---\n## 📊 Figures")
figures_dir = PROJECT_ROOT / "reports" / "figures"
for title, fname in {
    "Confusion Matrix": "confusion_matrix.png",
    "ROC Curve": "roc_curve.png",
    "Feature Importance": "feature_importance.png",
    "SHAP Summary": "shap_summary.png",
}.items():
    img = figures_dir / fname
    if img.exists():
        st.markdown(f"### {title}")
        st.image(str(img), use_container_width=True)

render_footer()
