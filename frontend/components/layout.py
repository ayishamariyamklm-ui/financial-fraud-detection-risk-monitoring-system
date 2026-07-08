"""Layout utilities."""

from typing import Literal
import streamlit as st


def setup_page(title: str = "Fraud Detection", icon: str = "🛡️", layout: Literal["centered", "wide"] = "wide") -> None:
    st.set_page_config(page_title=title, page_icon=icon, layout=layout, initial_sidebar_state="expanded")


def apply_css():
    st.markdown("""<style>
    .main-title {font-size:2.5rem;font-weight:bold;color:#1f77b4;border-bottom:3px solid #1f77b4;padding-bottom:1rem;margin-bottom:2rem}
    div[data-testid="stMetricValue"] {font-size:2rem;font-weight:bold}
    .stButton>button {width:100%;border-radius:8px;font-weight:600}
    </style>""", unsafe_allow_html=True)


def render_header(title, subtitle="", icon=""):
    full = f"{icon} {title}" if icon else title
    st.markdown(f'<div class="main-title">{full}</div>', unsafe_allow_html=True)
    if subtitle: st.markdown(f"*{subtitle}*")
    st.markdown("---")


def render_sidebar_info():
    st.sidebar.markdown("---")
    st.sidebar.info("🛡️ **Financial Fraud Detection**\n\nReal-time ML fraud detection.\n\n**Dataset**: PaySim (6.3M+ txns)")
    st.sidebar.markdown("**Version**: 1.0.0")


def show_api_status() -> bool:
    from frontend.services.api_client import is_api_available
    online = is_api_available()
    if online: st.sidebar.success("🟢 API: **Online**")
    else: st.sidebar.error("🔴 API: **Offline**\n`python scripts/run_api.py`")
    return online


def render_footer():
    st.markdown("---")
    st.caption("🛡️ Financial Fraud Detection v1.0.0 | FastAPI + XGBoost + Streamlit")
