"""Real-time ECG monitoring page with live waveform and predictions."""

import os
import time
import json
import requests
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from streamlit_autorefresh import st_autorefresh

st.set_page_config(page_title="Real-Time Monitor", page_icon=":heart:", layout="wide")

API_URL = os.getenv("API_URL", "http://localhost:8000")

st_autorefresh(interval=3000, key="ecg_refresh")

st.title("Real-Time ECG Monitor")

# ── Fetch latest data ──
try:
    latest = requests.get(f"{API_URL}/stream/latest", timeout=3).json()
    status = requests.get(f"{API_URL}/stream/status", timeout=3).json()
except Exception:
    st.error("Cannot reach the API. Ensure services are running with `docker-compose up`.")
    st.stop()

if "message" in latest:
    st.info(latest["message"])
    st.markdown(f"**Producer status:** {status.get('producer_status', 'unknown')}")
    st.markdown(f"**Samples produced:** {status.get('total_samples_produced', 0)}")
    st.stop()

# ── Top metrics row ──
col1, col2, col3, col4, col5 = st.columns(5)

bpm = latest.get("bpm")
prediction = latest.get("model_prediction", "N/A")
confidence = latest.get("model_confidence", 0)
quality_score = float(latest.get("signal_quality_score", 0))

col1.metric("Heart Rate", f"{bpm:.0f} BPM" if bpm else "-- BPM")
col2.metric("Classification", prediction.split("(")[0].strip() if prediction else "N/A")
col3.metric("Confidence", f"{confidence:.1f}%")
col4.metric("Signal Quality", f"{quality_score * 100:.0f}%")
col5.metric("Predictions", status.get("predictions_count", 0))

# ── ECG Waveform plot ──
st.subheader("ECG Waveform")

processed_window = latest.get("processed_window", [])
signal_window = latest.get("signal_window", [])

if processed_window:
    samples = np.array(processed_window)
    time_axis = np.arange(len(samples)) / 360.0

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=time_axis.tolist(),
        y=samples.tolist(),
        mode="lines",
        name="Processed ECG",
        line=dict(color="#1f77b4", width=1.5),
    ))
    fig.update_layout(
        xaxis_title="Time (seconds)",
        yaxis_title="Normalised Amplitude",
        height=350,
        margin=dict(l=50, r=20, t=30, b=40),
        template="plotly_white",
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)

# ── Raw signal plot ──
if signal_window:
    raw_samples = np.array(signal_window)
    raw_time = np.arange(len(raw_samples)) / 250.0

    fig_raw = go.Figure()
    fig_raw.add_trace(go.Scatter(
        x=raw_time.tolist(),
        y=raw_samples.tolist(),
        mode="lines",
        name="Raw ECG (ADC)",
        line=dict(color="#2ca02c", width=1),
    ))
    fig_raw.update_layout(
        xaxis_title="Time (seconds)",
        yaxis_title="ADC Value",
        height=250,
        margin=dict(l=50, r=20, t=30, b=40),
        template="plotly_white",
        showlegend=False,
    )
    st.plotly_chart(fig_raw, use_container_width=True)

# ── Class probabilities ──
st.subheader("Classification Probabilities")
probs = latest.get("probabilities", {})
if probs:
    prob_col1, prob_col2, prob_col3 = st.columns(3)
    colors = {"Bradycardia (<60 BPM)": "blue", "Normal (60-100 BPM)": "green", "Tachycardia (>100 BPM)": "red"}

    for col, (cls, prob) in zip([prob_col1, prob_col2, prob_col3], probs.items()):
        label = cls.split("(")[0].strip()
        col.markdown(f"**{label}**")
        col.progress(min(prob / 100.0, 1.0))
        col.markdown(f"{prob:.1f}%")

# ── Pipeline status ──
with st.expander("Pipeline Status"):
    st.json({
        "producer_status": status.get("producer_status"),
        "consumer_status": status.get("consumer_status"),
        "total_samples": status.get("total_samples_produced"),
        "predictions_count": status.get("predictions_count"),
        "current_scenario": status.get("last_scenario"),
        "signal_quality": latest.get("signal_quality"),
        "hr_classification": latest.get("hr_classification"),
        "hr_severity": latest.get("hr_severity"),
    })
