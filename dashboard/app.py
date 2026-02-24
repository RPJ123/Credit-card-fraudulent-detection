"""Streamlit monitoring dashboard for FraudShield AI."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

# ── Page config ──────────────────────────────────────────────────
st.set_page_config(
    page_title="FraudShield AI – Dashboard",
    page_icon="🛡️",
    layout="wide",
)

API_URL = "http://localhost:8000"

# ── Sidebar ──────────────────────────────────────────────────────
st.sidebar.title("🛡️ FraudShield AI")
page = st.sidebar.radio(
    "Navigation",
    ["Overview", "Real-Time Monitor", "Model Performance", "Data Drift", "Transaction Lookup"],
)


# ── Helper functions ─────────────────────────────────────────────

@st.cache_data(ttl=300)
def load_data():
    path = Path("data/processed/transactions.parquet")
    if path.exists():
        return pd.read_parquet(path)
    csv_path = Path("data/raw/creditcard.csv")
    if csv_path.exists():
        return pd.read_csv(csv_path)
    return pd.DataFrame()


def call_predict(features: dict):
    try:
        resp = requests.post(f"{API_URL}/predict", json={"transaction_features": features}, timeout=5)
        return resp.json()
    except Exception as e:
        return {"error": str(e)}


# ── Pages ────────────────────────────────────────────────────────

def page_overview():
    st.title("📊 Platform Overview")
    df = load_data()
    if df.empty:
        st.warning("No data found. Place creditcard.csv in data/raw/")
        return

    total = len(df)
    fraud = int(df["Class"].sum()) if "Class" in df.columns else 0
    legit = total - fraud

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Transactions", f"{total:,}")
    c2.metric("Legitimate", f"{legit:,}")
    c3.metric("Fraudulent", f"{fraud:,}")
    c4.metric("Fraud Rate", f"{fraud / max(total, 1):.4%}")

    st.subheader("Transaction Amount Distribution")
    fig = px.histogram(
        df, x="Amount", nbins=100, color="Class" if "Class" in df.columns else None,
        color_discrete_map={0: "#2ecc71", 1: "#e74c3c"},
        labels={"Class": "Label"},
        log_y=True,
    )
    fig.update_layout(template="plotly_dark", height=400)
    st.plotly_chart(fig, use_container_width=True)

    if "Time" in df.columns:
        st.subheader("Transactions Over Time")
        df["Hour"] = (df["Time"] % 86400) / 3600
        fig2 = px.histogram(df, x="Hour", nbins=48, color="Class" if "Class" in df.columns else None,
                            color_discrete_map={0: "#2ecc71", 1: "#e74c3c"})
        fig2.update_layout(template="plotly_dark", height=350)
        st.plotly_chart(fig2, use_container_width=True)


def page_realtime():
    st.title("⚡ Real-Time Monitor")
    st.info("Enter transaction features below to get an instant fraud score.")

    with st.form("predict_form"):
        cols = st.columns(4)
        features = {}
        for i in range(1, 29):
            col_idx = (i - 1) % 4
            features[f"V{i}"] = cols[col_idx].number_input(f"V{i}", value=0.0, format="%.4f")
        c1, c2 = st.columns(2)
        features["Amount"] = c1.number_input("Amount", value=100.0, min_value=0.0)
        features["Time"] = c2.number_input("Time", value=0.0, min_value=0.0)
        submitted = st.form_submit_button("🔍 Score Transaction")

    if submitted:
        with st.spinner("Scoring…"):
            result = call_predict(features)
        if "error" in result:
            st.error(f"API error: {result['error']}")
        else:
            risk = result.get("risk_level", "UNKNOWN")
            color_map = {"HIGH": "🔴", "MEDIUM": "🟡", "LOW": "🟢", "MINIMAL": "⚪"}
            icon = color_map.get(risk, "⚪")
            st.subheader(f"{icon} Risk Level: {risk}")
            m1, m2, m3 = st.columns(3)
            m1.metric("Fraud Probability", f"{result['fraud_probability']:.6f}")
            m2.metric("Risk Level", risk)
            m3.metric("Latency", f"{result.get('latency_ms', 0):.1f} ms")
            if result.get("alert"):
                st.error("⚠️ HIGH-RISK ALERT – This transaction triggered an alert!")


def page_performance():
    st.title("📈 Model Performance")
    metrics_path = Path("data/processed/model_metrics.json")
    if metrics_path.exists():
        with open(metrics_path) as f:
            all_metrics = json.load(f)
        models = list(all_metrics.keys())
        metric_names = ["precision", "recall", "f1", "roc_auc", "avg_precision"]
        df_metrics = pd.DataFrame(all_metrics).T[metric_names]

        st.dataframe(df_metrics.style.highlight_max(axis=0, color="#2ecc71"), use_container_width=True)

        fig = go.Figure()
        for m in metric_names:
            fig.add_trace(go.Bar(name=m, x=models, y=df_metrics[m]))
        fig.update_layout(barmode="group", template="plotly_dark", height=400)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No model metrics found. Train models first, then metrics will appear here.")


def page_drift():
    st.title("📉 Data Drift Monitoring")
    drift_html = Path("data/drift/data_drift_report.html")
    if drift_html.exists():
        import streamlit.components.v1 as components
        html_content = drift_html.read_text(encoding="utf-8")
        components.html(html_content, height=800, scrolling=True)
    else:
        st.info("No drift report generated yet. Run the drift detector to see results.")


def page_lookup():
    st.title("🔎 Transaction Lookup")
    df = load_data()
    if df.empty:
        st.warning("No data loaded.")
        return
    idx = st.number_input("Transaction index", min_value=0, max_value=len(df) - 1, value=0)
    row = df.iloc[idx]
    st.json(row.to_dict())


# ── Router ───────────────────────────────────────────────────────
_PAGES = {
    "Overview": page_overview,
    "Real-Time Monitor": page_realtime,
    "Model Performance": page_performance,
    "Data Drift": page_drift,
    "Transaction Lookup": page_lookup,
}
_PAGES[page]()
