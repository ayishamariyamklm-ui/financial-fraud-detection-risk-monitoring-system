"""Chart components using Plotly."""

from typing import List
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def plot_class_distribution(df):
    counts = df["isFraud"].value_counts().rename({0: "Normal", 1: "Fraud"})
    return px.pie(
        values=counts.values,
        names=counts.index,
        title="Class Distribution",
        color=counts.index,
        color_discrete_map={"Normal": "#28a745", "Fraud": "#dc3545"},
        hole=0.4,
    )


def plot_fraud_by_type(df):
    g = (
        df.groupby("type")
        .agg(total=("isFraud", "count"), fraud=("isFraud", "sum"))
        .reset_index()
    )
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=g["type"],
            y=g["total"] - g["fraud"],
            name="Normal",
            marker_color="#28a745",
        )
    )
    fig.add_trace(
        go.Bar(x=g["type"], y=g["fraud"], name="Fraud", marker_color="#dc3545")
    )
    fig.update_layout(title="Fraud by Type", barmode="stack", height=400)
    return fig


def plot_amount_distribution(df, log_scale=True):
    df2 = df.copy()
    df2["Class"] = (
        df2["isFraud"].map({0: "Normal", 1: "Fraud"})
        if "isFraud" in df2.columns
        else "All"
    )
    fig = px.histogram(
        df2,
        x="amount",
        color="Class",
        nbins=50,
        title="Amount Distribution",
        color_discrete_map={"Normal": "#28a745", "Fraud": "#dc3545"},
        opacity=0.7,
    )
    if log_scale:
        fig.update_xaxes(type="log")
    return fig


def plot_risk_gauge(risk_score, threshold=50):
    return go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=risk_score,
            domain={"x": [0, 1], "y": [0, 1]},
            title={"text": "Risk Score"},
            delta={"reference": threshold},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "darkblue"},
                "steps": [
                    {"range": [0, 30], "color": "#d4edda"},
                    {"range": [30, 50], "color": "#fff3cd"},
                    {"range": [50, 70], "color": "#ffe5d0"},
                    {"range": [70, 100], "color": "#f8d7da"},
                ],
                "threshold": {
                    "line": {"color": "red", "width": 4},
                    "thickness": 0.75,
                    "value": threshold,
                },
            },
        )
    ).update_layout(height=400)


def plot_shap_contributions(contributions: List[dict]):
    df = pd.DataFrame(contributions).sort_values("shap_value", key=abs, ascending=True)
    df["color"] = df["shap_value"].apply(lambda x: "#dc3545" if x > 0 else "#28a745")
    return go.Figure(
        go.Bar(
            x=df["shap_value"],
            y=df["feature"],
            orientation="h",
            marker_color=df["color"],
            text=[f"{v:.4f}" for v in df["shap_value"]],
            textposition="outside",
        )
    ).update_layout(title="SHAP Contributions", height=500)
