"""Tests for the FastAPI endpoints."""

import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock
import numpy as np


@pytest.fixture
def client():
    with patch("services.api.main.load_model") as mock_load:
        mock_model = MagicMock()
        mock_model.input_shape = (None, 3600, 1)
        mock_model.output_shape = (None, 3)
        mock_model.count_params.return_value = 50000
        mock_load.return_value = mock_model
        from services.api.main import app
        yield TestClient(app)


def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "healthy"
    assert "model_loaded" in data


def test_predict_endpoint_rejects_short_signal(client):
    resp = client.post("/ecg/predict", json={"signal": [1.0] * 10, "sampling_rate": 250})
    assert resp.status_code == 422


def test_predict_endpoint_with_valid_signal(client):
    with patch("services.api.routes.ecg.load_model") as mock_lm:
        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([[0.1, 0.8, 0.1]])
        mock_lm.return_value = mock_model

        signal = (np.sin(np.linspace(0, 20 * np.pi, 2500)) * 400 + 512).tolist()
        resp = client.post("/ecg/predict", json={"signal": signal, "sampling_rate": 250})
        assert resp.status_code == 200
        data = resp.json()
        assert "prediction" in data
        assert "confidence" in data
        assert "bpm" in data
