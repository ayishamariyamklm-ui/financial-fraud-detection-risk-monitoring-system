"""System Monitoring."""

import sys
import time
from datetime import datetime
from pathlib import Path
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from frontend.components.layout import (
    setup_page,
    apply_css,
    render_header,
    render_sidebar_info,
    render_footer,
)
from frontend.services.api_client import get_api_client

setup_page(title="System Monitoring", icon="🔧")
apply_css()
render_header("System Monitoring", "API health & metrics", "🔧")

st.sidebar.title("🔧 Monitoring")
auto = st.sidebar.checkbox("🔄 Auto-refresh (10s)")
render_sidebar_info()

client = get_api_client()

st.markdown("## 🏥 API Health")
health = client.detailed_health()

if health:
    c1, c2, c3 = st.columns(3)
    with c1:
        model_ok = health.get("checks", {}).get("model", False)
        st.metric("Model", f"{'✅ Loaded' if model_ok else '❌ Not Loaded'}")
    with c2:
        db_ok = health.get("checks", {}).get("database", False)
        st.metric("Database", f"{'✅ Connected' if db_ok else '❌ Offline'}")
    with c3:
        st.metric("Status", health.get("status", "unknown"))
else:
    st.error("❌ API OFFLINE\nStart: `python scripts/run_api.py`")
    render_footer()
    st.stop()

st.markdown("---\n## 📊 Metrics")
metrics = client.get_metrics()
if metrics:
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.metric("Total", f"{metrics.get('total_predictions', 0):,}")
    with c2:
        st.metric("🚨 Fraud", f"{metrics.get('fraud_predictions', 0):,}")
    with c3:
        st.metric("✅ Normal", f"{metrics.get('normal_predictions', 0):,}")
    with c4:
        st.metric("Latency", f"{metrics.get('average_latency_ms', 0):.2f}ms")
    with c5:
        st.metric("Uptime", f"{metrics.get('uptime_seconds', 0)/3600:.1f}h")

st.markdown("---\n## 🤖 Model Info")
info = client.get_model_info()
if info:
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Model", info.get("model_name", "N/A"))
    with c2:
        st.metric("Version", info.get("model_version", "N/A"))
    with c3:
        st.metric("Threshold", f"{info.get('threshold', 0):.4f}")

    perf = info.get("performance")
    if perf:
        st.markdown("### Performance")
        cols = st.columns(len(perf))
        for i, (k, v) in enumerate(perf.items()):
            with cols[i]:
                st.metric(k.replace("_", " ").title(), f"{v:.4f}")

st.markdown("---\n## ⚙️ Config")
config = client.get_config()
if config:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### Risk Thresholds")
        for k, v in config.get("risk_thresholds", {}).items():
            st.markdown(f"- **{k}**: `{v}`")
    with c2:
        st.markdown("### Info")
        st.markdown(f"- **Project**: {config.get('project', 'N/A')}")
        st.markdown(f"- **Version**: {config.get('version', 'N/A')}")
        st.markdown(f"- **Environment**: {config.get('environment', 'N/A')}")

st.caption(f"🕐 Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

if auto:
    time.sleep(10)
    st.rerun()

render_footer()
