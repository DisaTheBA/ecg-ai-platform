"""ECG AI Platform — Streamlit Dashboard entry point."""

import streamlit as st

st.set_page_config(
    page_title="ECG AI Platform",
    page_icon=":anatomical_heart:",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.sidebar.title("ECG AI Platform")
st.sidebar.markdown("Real-time AI-powered ECG monitoring")
st.sidebar.divider()
st.sidebar.markdown("""
**Architecture**
- **Streaming**: Redis Streams
- **Model**: 1D-CNN (MIT-BIH)
- **Explainability**: RAG + LangChain
- **Monitoring**: Prometheus + Grafana
""")

st.title("ECG AI Platform")
st.markdown("""
### Real-time AI-Powered ECG Monitoring

This platform transforms a hardware ECG project into a production-grade AI system featuring:

| Component | Technology |
|---|---|
| Data Ingestion | ECG Simulator + Redis Streams |
| Signal Processing | Bandpass filter, normalisation, R-peak detection |
| Model Serving | TensorFlow 1D-CNN via FastAPI |
| Explainable AI | RAG pipeline with medical knowledge + LangChain |
| Observability | Prometheus metrics + Grafana dashboards |
| Frontend | Streamlit real-time dashboard |

**Navigate** using the sidebar to access:
- **Real-Time Monitor** — Live ECG waveforms and predictions
- **History** — Prediction trends and analytics
- **AI Explanations** — RAG-powered clinical interpretations
""")

col1, col2, col3 = st.columns(3)

import os
import requests

API_URL = os.getenv("API_URL", "http://localhost:8000")

try:
    resp = requests.get(f"{API_URL}/health", timeout=3)
    health = resp.json()
    col1.metric("API Status", health.get("status", "unknown"))
    col2.metric("Model Loaded", "Yes" if health.get("model_loaded") else "No")
    col3.metric("Redis", "Connected" if health.get("redis_connected") else "Disconnected")
except Exception:
    col1.metric("API Status", "Offline")
    col2.metric("Model Loaded", "N/A")
    col3.metric("Redis", "N/A")
    st.warning("API server is not reachable. Make sure all services are running with `docker-compose up`.")
