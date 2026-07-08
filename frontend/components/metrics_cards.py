"""Metric cards."""

import streamlit as st


def render_fraud_summary(stats: dict):
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("💰 Total Transactions", f"{stats.get('total_transactions',0):,}")
    with c2:
        st.metric(
            "🚨 Fraud Detected",
            f"{stats.get('fraud_transactions',0):,}",
            delta=f"{stats.get('fraud_rate',0):.3f}%",
            delta_color="inverse",
        )
    with c3:
        st.metric("💵 Total Amount", f"${stats.get('total_amount',0):,.0f}")
    with c4:
        st.metric("💸 Fraud Amount", f"${stats.get('fraud_amount',0):,.0f}")


def render_model_metrics(perf: dict):
    m = perf.get("best_metrics", {})
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.metric("🎯 Accuracy", f"{m.get('accuracy',0):.2%}")
    with c2:
        st.metric("🎯 Precision", f"{m.get('precision',0):.2%}")
    with c3:
        st.metric("🔍 Recall", f"{m.get('recall',0):.2%}")
    with c4:
        st.metric("⚖️ F1", f"{m.get('f1_score',0):.4f}")
    with c5:
        st.metric("📈 ROC-AUC", f"{m.get('roc_auc',0):.4f}")


def render_risk_card(risk_level: str, probability: float):
    colors = {
        "LOW": ("#d4edda", "#28a745", "✅"),
        "MEDIUM": ("#fff3cd", "#ffc107", "⚠️"),
        "HIGH": ("#ffe5d0", "#fd7e14", "🚨"),
        "CRITICAL": ("#f8d7da", "#dc3545", "🛑"),
    }
    bg, border, icon = colors.get(risk_level, ("#e2e3e5", "#6c757d", "❓"))
    st.markdown(
        f'<div style="background:{bg};border-left:8px solid {border};padding:20px;border-radius:10px;margin:10px 0"><h2 style="margin:0;color:{border}">{icon} {risk_level} RISK</h2><p style="font-size:24px;margin:10px 0 0">Fraud Probability: <strong>{probability:.2%}</strong></p></div>',
        unsafe_allow_html=True,
    )
