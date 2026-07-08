"""Transaction Risk Predictor."""

import sys
from pathlib import Path
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from frontend.components.charts import plot_risk_gauge, plot_shap_contributions
from frontend.components.layout import (
    setup_page,
    apply_css,
    render_header,
    render_sidebar_info,
    show_api_status,
    render_footer,
)
from frontend.components.metrics_cards import render_risk_card
from frontend.services.prediction_client import (
    format_prediction,
    make_prediction,
    make_batch_predictions,
    dataframe_to_transactions,
)

setup_page(title="Risk Predictor", icon="🎯")
apply_css()
render_header("Transaction Risk Predictor", "Real-time fraud detection", "🎯")

st.sidebar.title("🎯 Mode")
mode = st.sidebar.radio(
    "Select", ["Single Transaction", "Batch Upload", "Sample Transactions"]
)
api_online = show_api_status()
render_sidebar_info()

if not api_online:
    st.error("❌ API offline! Start: `python scripts/run_api.py`")
    render_footer()
    st.stop()

if mode == "Single Transaction":
    st.markdown("### 📝 Enter Transaction")
    with st.form("pred_form"):
        c1, c2 = st.columns(2)
        with c1:
            step = st.number_input("⏱️ Step", 0, 744, 100)
            tx_type = st.selectbox(
                "🏷️ Type",
                ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"],
                index=4,
            )
            amount = st.number_input("💰 Amount ($)", 0.0, value=5000.0, step=100.0)
        with c2:
            name_orig = st.text_input("👤 Sender", "C1234567890")
            old_bal = st.number_input("💵 Sender Old Bal", 0.0, value=10000.0)
            new_bal = st.number_input("💵 Sender New Bal", 0.0, value=5000.0)
        c3, c4 = st.columns(2)
        with c3:
            name_dest = st.text_input("👤 Receiver", "C9876543210")
            old_bal_d = st.number_input("💵 Receiver Old Bal", 0.0, value=0.0)
        with c4:
            new_bal_d = st.number_input("💵 Receiver New Bal", 0.0, value=5000.0)
            explain = st.checkbox("🔍 SHAP Explanation")
        submit = st.form_submit_button(
            "🔮 Predict", type="primary", use_container_width=True
        )

    if submit:
        tx = {
            "step": step,
            "type": tx_type,
            "amount": amount,
            "nameOrig": name_orig,
            "oldbalanceOrg": old_bal,
            "newbalanceOrig": new_bal,
            "nameDest": name_dest,
            "oldbalanceDest": old_bal_d,
            "newbalanceDest": new_bal_d,
        }
        with st.spinner("🔮 Analyzing..."):
            result = make_prediction(tx, explain)

        if result and not result.get("error"):
            fmt = format_prediction(result)
            st.markdown("---\n### 🎯 Result")
            render_risk_card(fmt["risk_level"], result.get("fraud_probability", 0))
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.metric("Verdict", fmt["verdict"])
            with c2:
                st.metric("Probability", fmt["probability"])
            with c3:
                st.metric("Risk Score", fmt["risk_score"])
            with c4:
                st.metric("Latency", f"{result.get('prediction_time_ms',0):.2f}ms")
            st.info(fmt["recommendation"])
            st.plotly_chart(
                plot_risk_gauge(
                    result.get("risk_score", 0), result.get("threshold_used", 50) * 100
                ),
                use_container_width=True,
            )
            if explain and result.get("top_contributions"):
                st.markdown("### 🔍 SHAP")
                st.plotly_chart(
                    plot_shap_contributions(result["top_contributions"]),
                    use_container_width=True,
                )
        else:
            st.error("❌ Prediction failed")

elif mode == "Batch Upload":
    st.markdown("### 📂 Upload CSV")
    st.info(
        "**Required**: step, type, amount, nameOrig, oldbalanceOrg, newbalanceOrig, nameDest, oldbalanceDest, newbalanceDest (max 1000)"
    )
    uploaded = st.file_uploader("CSV file", type=["csv"])
    if uploaded:
        df = pd.read_csv(uploaded)
        st.dataframe(df.head(10), use_container_width=True)
        if len(df) > 1000:
            st.warning("⚠️ Only first 1000 rows")
            df = df.head(1000)
        if st.button("🚀 Predict", type="primary"):
            txs = dataframe_to_transactions(df)
            if txs:
                with st.spinner(f"🔮 Predicting {len(txs)}..."):
                    result = make_batch_predictions(txs)
                if result and "predictions" in result:
                    st.success(
                        f"✅ {result['total_transactions']} predictions in {result['processing_time_ms']:.2f}ms"
                    )
                    c1, c2, c3, c4 = st.columns(4)
                    with c1:
                        st.metric("Total", result["total_transactions"])
                    with c2:
                        st.metric("🚨 Fraud", result["fraud_count"])
                    with c3:
                        st.metric("✅ Normal", result["normal_count"])
                    with c4:
                        st.metric("Avg Risk", f"{result['average_risk_score']:.1f}")
                    rdf = pd.DataFrame(result["predictions"])
                    st.dataframe(rdf, use_container_width=True, hide_index=True)
                    st.download_button(
                        "📥 Download",
                        rdf.to_csv(index=False).encode("utf-8"),
                        "predictions.csv",
                        "text/csv",
                    )

else:  # Sample
    st.markdown("### 📋 Sample Transactions")
    samples = {
        "🚨 Suspicious Transfer": {
            "step": 1,
            "type": "TRANSFER",
            "amount": 181,
            "nameOrig": "C1",
            "oldbalanceOrg": 181,
            "newbalanceOrig": 0,
            "nameDest": "C2",
            "oldbalanceDest": 0,
            "newbalanceDest": 0,
        },
        "✅ Normal Payment": {
            "step": 100,
            "type": "PAYMENT",
            "amount": 50.5,
            "nameOrig": "C3",
            "oldbalanceOrg": 5000,
            "newbalanceOrig": 4949.5,
            "nameDest": "M1",
            "oldbalanceDest": 0,
            "newbalanceDest": 0,
        },
        "🛑 Large Cash Out": {
            "step": 250,
            "type": "CASH_OUT",
            "amount": 200000,
            "nameOrig": "C4",
            "oldbalanceOrg": 200000,
            "newbalanceOrig": 0,
            "nameDest": "C5",
            "oldbalanceDest": 0,
            "newbalanceDest": 200000,
        },
    }
    selected = st.selectbox("Select:", list(samples.keys()))
    st.json(samples[selected])
    if st.button("🔮 Predict", type="primary"):
        with st.spinner("Analyzing..."):
            result = make_prediction(samples[selected], True)
        if result and not result.get("error"):
            fmt = format_prediction(result)
            render_risk_card(fmt["risk_level"], result.get("fraud_probability", 0))
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("Verdict", fmt["verdict"])
            with c2:
                st.metric("Probability", fmt["probability"])
            with c3:
                st.metric("Risk Score", fmt["risk_score"])
            st.info(fmt["recommendation"])
            if result.get("top_contributions"):
                st.plotly_chart(
                    plot_shap_contributions(result["top_contributions"]),
                    use_container_width=True,
                )

render_footer()
