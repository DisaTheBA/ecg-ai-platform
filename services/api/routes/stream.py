"""Streaming endpoints — latest readings, status, and WebSocket feed."""

import os
import json
import asyncio
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
import redis

from services.api.schemas import StreamStatus, LatestReading

router = APIRouter(prefix="/stream", tags=["Streaming"])

REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))


def _redis():
    return redis.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=True)


@router.get("/status", response_model=StreamStatus)
def stream_status():
    """Get current status of the streaming pipeline."""
    r = _redis()
    return StreamStatus(
        producer_status=r.get("ecg:producer:status") or "stopped",
        consumer_status=r.get("ecg:consumer:status") or "stopped",
        total_samples_produced=int(r.get("ecg:producer:total_samples") or 0),
        predictions_count=int(r.get("ecg:consumer:predictions_count") or 0),
        last_prediction=r.get("ecg:consumer:last_prediction") or "N/A",
        last_bpm=float(r.get("ecg:consumer:last_bpm") or 0),
        last_scenario=r.get("ecg:producer:last_scenario") or "N/A",
    )


@router.get("/latest")
def get_latest_reading():
    """Get the most recent processed ECG reading."""
    r = _redis()
    raw = r.get("ecg:latest")
    if not raw:
        return {"message": "No data available yet — waiting for pipeline to produce results."}

    data = json.loads(raw)
    data["probabilities"] = json.loads(data["probabilities"]) if isinstance(data["probabilities"], str) else data["probabilities"]
    data["signal_window"] = json.loads(data["signal_window"]) if isinstance(data["signal_window"], str) else data["signal_window"]
    data["processed_window"] = json.loads(data["processed_window"]) if isinstance(data["processed_window"], str) else data["processed_window"]
    return data


@router.get("/history")
def get_history(limit: int = 50):
    """Get recent prediction history."""
    r = _redis()
    raw_list = r.lrange("ecg:history", 0, limit - 1)
    history = []
    for raw in raw_list:
        entry = json.loads(raw)
        entry["probabilities"] = json.loads(entry["probabilities"]) if isinstance(entry["probabilities"], str) else entry["probabilities"]
        entry.pop("signal_window", None)
        entry.pop("processed_window", None)
        history.append(entry)
    return {"history": history, "count": len(history)}


@router.websocket("/ws")
async def websocket_ecg_feed(websocket: WebSocket):
    """WebSocket endpoint for real-time ECG data streaming to clients."""
    await websocket.accept()
    r = _redis()
    last_id = "$"

    try:
        while True:
            entries = r.xread({"ecg:processed": last_id}, count=1, block=1000)
            if entries:
                for stream_name, messages in entries:
                    for msg_id, data in messages:
                        last_id = msg_id
                        if "probabilities" in data and isinstance(data["probabilities"], str):
                            data["probabilities"] = json.loads(data["probabilities"])
                        if "signal_window" in data and isinstance(data["signal_window"], str):
                            data["signal_window"] = json.loads(data["signal_window"])
                        if "processed_window" in data and isinstance(data["processed_window"], str):
                            data["processed_window"] = json.loads(data["processed_window"])
                        await websocket.send_json(data)
            else:
                await asyncio.sleep(0.1)
    except WebSocketDisconnect:
        pass
