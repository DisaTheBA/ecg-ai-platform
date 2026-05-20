# ECG AI Platform

Real-time AI-powered ECG monitoring platform with streaming data pipelines, model serving, explainable AI (RAG + LLM), and system observability.

## Architecture

```
                    +-----------------+
                    |  ECG Simulator  |   (replaces Arduino AD8232)
                    +--------+--------+
                             |
                      Redis Streams
                      (ecg:raw)
                             |
                    +--------v--------+
                    |    Consumer     |   Signal processing + Model inference
                    |  (Pipeline +    |   Bandpass filter -> Normalize -> BPM ->
                    |   Model)        |   1D-CNN prediction
                    +--------+--------+
                             |
                      Redis Streams
                      (ecg:processed)
                             |
              +--------------+--------------+
              |                             |
     +--------v--------+          +--------v--------+
     |   FastAPI        |          | Streamlit        |
     |   Backend        |          | Dashboard        |
     |  - REST API      |<-------->| - Real-time      |
     |  - WebSocket     |          |   monitor        |
     |  - RAG/LLM      |          | - History         |
     |  - Prometheus    |          | - AI Explain      |
     +--------+---------+          +-----------------+
              |
     +--------v--------+
     |  Prometheus +    |
     |  Grafana         |
     +-----------------+
```

## Tech Stack

| Layer | Technology |
|---|---|
| Data Ingestion | Synthetic ECG Simulator + Redis Streams |
| Signal Processing | SciPy bandpass filter, Z-score normalisation, R-peak detection |
| Model Serving | TensorFlow 1D-CNN (MIT-BIH trained) via FastAPI |
| Explainable AI | LangChain + Azure OpenAI + FAISS RAG (with rule-based fallback) |
| Streaming | Redis Streams (producer/consumer pattern) |
| Dashboard | Streamlit with Plotly real-time charts |
| Monitoring | Prometheus + Grafana (prediction latency, throughput, BPM, signal quality) |
| Infrastructure | Docker Compose |

## Quick Start

### Prerequisites
- Docker & Docker Compose
- (Optional) Azure OpenAI for LLM-powered explanations

### Run

```bash
# 1. Clone and enter the project
cd ecg-ai-platform

# 2. Create environment file
cp .env.example .env

# 3. Launch all services
docker-compose up --build
```

### Access

| Service | URL |
|---|---|
| Streamlit Dashboard | http://localhost:8501 |
| FastAPI Docs (Swagger) | http://localhost:8000/docs |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 (admin / ecgplatform) |

## Services

### ECG Simulator (`services/simulator/`)
Generates realistic ECG waveforms using a sum-of-Gaussians PQRST model. Cycles through bradycardia, normal, and tachycardia scenarios to demonstrate all classification classes.

### Signal Pipeline (`services/pipeline/`)
- **Filtering**: Butterworth bandpass (0.5-40 Hz) + 50Hz notch filter
- **Preprocessing**: Z-score normalisation with outlier clipping, resampling (250Hz -> 360Hz)
- **BPM Estimation**: R-peak detection with adaptive thresholding and RR interval analysis

### Model Serving (`services/model/`)
Serves the pre-trained 1D-CNN model (trained on MIT-BIH Arrhythmia Database) for 3-class BPM classification:
- Bradycardia (<60 BPM)
- Normal (60-100 BPM)
- Tachycardia (>100 BPM)

### RAG + LLM (`services/rag/`)
Retrieval-Augmented Generation pipeline for clinical ECG explanations:
- **Knowledge Base**: 10 medical ECG documents covering classifications, clinical management, and signal processing
- **Retriever**: FAISS vector store with Azure OpenAI embeddings (falls back to TF-IDF in demo mode)
- **Chain**: LangChain with Azure OpenAI GPT-4o (falls back to rule-based engine in demo mode)

### Streaming (`services/streaming/`)
Redis Streams-based real-time data pipeline:
- **Producer**: Publishes simulated ECG samples at 250Hz
- **Consumer**: Processes windows, runs model inference, publishes results

## Enable Azure OpenAI (Optional)

To enable LLM-powered explanations, provision Azure OpenAI and update `.env`:

```bash
AZURE_OPENAI_API_KEY=your-key
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_DEPLOYMENT=gpt-4o
AZURE_OPENAI_EMBEDDING_DEPLOYMENT=text-embedding-3-small
AZURE_OPENAI_API_VERSION=2024-12-01-preview
```

Without these, the platform runs in demo mode with rule-based explanations and TF-IDF retrieval.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Health check |
| POST | `/ecg/predict` | One-shot ECG classification |
| GET | `/stream/latest` | Latest processed reading |
| GET | `/stream/status` | Pipeline status |
| GET | `/stream/history` | Prediction history |
| WS | `/stream/ws` | WebSocket real-time feed |
| POST | `/explain/` | RAG-powered clinical explanation |
| GET | `/metrics` | Prometheus metrics |

## Testing

```bash
pip install -r requirements.txt
pytest tests/ -v
```

## Project Origin

Built from an academic ECG project (DES371S Industrial Computing Design Project 3) featuring:
- Arduino Uno + AD8232 ECG sensor at 250Hz
- 1D-CNN trained on MIT-BIH Arrhythmia Database
- Real-time matplotlib classification system

Transformed into a production-grade platform demonstrating AI/Data engineering skills.
