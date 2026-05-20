"""Prediction history and analytics page."""

import os
import requests
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from datetime import datetime

st.set_page_config(page_title="History & Analytics", page_icon=":chart_with_upwards_trend:", layout="wide")

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.title("Prediction History & Analytics")

limit = st.sidebar.slider("History limit", 10, 500, 100)

try:
    resp = requests.get(f"{API_URL}/stream/history", params={"limit": limit}, timeout=5)
    data = resp.json()
except Exception:
    st.error("Cannot reach the API.")
    st.stop()

history = data.get("history", [])
if not history:
    st.info("No prediction history yet. Start the pipeline with `docker-compose up`.")
    st.stop()

df = pd.DataFrame(history)
df["time"] = pd.to_datetime(df["timestamp"], unit="s")
df["bpm"] = pd.to_numeric(df["bpm"], errors="coerce")
df["model_confidence"] = pd.to_numeric(df["model_confidence"], errors="coerce")
df["signal_quality_score"] = pd.to_numeric(df["signal_quality_score"], errors="coerce")

# ── Summary metrics ──
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Predictions", len(df))
col2.metric("Avg BPM", f"{df['bpm'].mean():.1f}" if df["bpm"].notna().any() else "N/A")
col3.metric("Avg Confidence", f"{df['model_confidence'].mean():.1f}%")
col4.metric("Avg Signal Quality", f"{df['signal_quality_score'].mean() * 100:.0f}%")

# ── BPM over time ──
st.subheader("Heart Rate Trend")
bpm_df = df.dropna(subset=["bpm"])
if not bpm_df.empty:
    fig_bpm = go.Figure()
    fig_bpm.add_trace(go.Scatter(
        x=bpm_df["time"], y=bpm_df["bpm"],
        mode="lines+markers", name="BPM",
        line=dict(color="#1f77b4"),
    ))
    fig_bpm.add_hline(y=60, line_dash="dash", line_color="blue", annotation_text="Bradycardia threshold")
    fig_bpm.add_hline(y=100, line_dash="dash", line_color="red", annotation_text="Tachycardia threshold")
    fig_bpm.update_layout(
        yaxis_title="BPM", xaxis_title="Time",
        height=350, template="plotly_white",
        margin=dict(l=50, r=20, t=30, b=40),
    )
    st.plotly_chart(fig_bpm, use_container_width=True)

# ── Classification distribution ──
st.subheader("Classification Distribution")
col_left, col_right = st.columns(2)

with col_left:
    class_counts = df["model_prediction"].value_counts()
    fig_pie = px.pie(
        values=class_counts.values,
        names=class_counts.index,
        color_discrete_map={
            "Bradycardia (<60 BPM)": "#1f77b4",
            "Normal (60-100 BPM)": "#2ca02c",
            "Tachycardia (>100 BPM)": "#d62728",
        },
    )
    fig_pie.update_layout(height=300, margin=dict(l=20, r=20, t=30, b=20))
    st.plotly_chart(fig_pie, use_container_width=True)

with col_right:
    fig_conf = go.Figure()
    fig_conf.add_trace(go.Scatter(
        x=df["time"], y=df["model_confidence"],
        mode="lines", name="Confidence",
        line=dict(color="#ff7f0e"),
    ))
    fig_conf.update_layout(
        yaxis_title="Confidence (%)", xaxis_title="Time",
        height=300, template="plotly_white",
        margin=dict(l=50, r=20, t=30, b=40),
    )
    st.plotly_chart(fig_conf, use_container_width=True)

# ── Signal quality trend ──
st.subheader("Signal Quality Over Time")
fig_quality = go.Figure()
fig_quality.add_trace(go.Scatter(
    x=df["time"], y=df["signal_quality_score"],
    mode="lines+markers", name="Quality Score",
    line=dict(color="#9467bd"),
    fill="tozeroy",
))
fig_quality.update_layout(
    yaxis_title="Quality Score (0-1)", xaxis_title="Time",
    height=250, template="plotly_white",
    margin=dict(l=50, r=20, t=30, b=40),
)
st.plotly_chart(fig_quality, use_container_width=True)

# ── Raw data table ──
with st.expander("Raw Prediction Data"):
    display_cols = ["time", "bpm", "model_prediction", "model_confidence", "hr_severity", "signal_quality"]
    st.dataframe(df[display_cols].sort_values("time", ascending=False), use_container_width=True)
