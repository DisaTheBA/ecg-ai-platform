"""FastAPI application — ECG AI Platform API."""

import os
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from prometheus_fastapi_instrumentator import Instrumentator

from services.model.predictor import load_model
from services.monitoring.metrics import MODEL_INFO

logging.basicConfig(level=logging.INFO, format="%(asctime)s [API] %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading ECG classification model...")
    model = load_model()
    MODEL_INFO.info({
        "input_shape": str(model.input_shape),
        "output_shape": str(model.output_shape),
        "parameters": str(model.count_params()),
    })
    logger.info("Model loaded. API ready.")
    yield
    logger.info("Shutting down API.")


app = FastAPI(
    title="ECG AI Platform",
    description="Real-time AI-powered ECG monitoring with streaming pipelines, model serving, and explainable AI (RAG + LLM).",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

Instrumentator().instrument(app).expose(app)

# ── Routes ──
from services.api.routes.ecg import router as ecg_router
from services.api.routes.stream import router as stream_router
from services.api.routes.explain import router as explain_router

app.include_router(ecg_router)
app.include_router(stream_router)
app.include_router(explain_router)


@app.get("/health")
def health_check():
    import redis
    redis_ok = False
    try:
        r = redis.Redis(
            host=os.getenv("REDIS_HOST", "localhost"),
            port=int(os.getenv("REDIS_PORT", "6379")),
        )
        r.ping()
        redis_ok = True
    except Exception:
        pass

    return {
        "status": "healthy",
        "model_loaded": load_model() is not None,
        "redis_connected": redis_ok,
        "version": "1.0.0",
    }
