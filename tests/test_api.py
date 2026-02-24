"""Tests for the FastAPI prediction endpoint."""

import pytest
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient


@pytest.fixture
def mock_predictor():
    predictor = MagicMock()
    predictor.score_transaction.return_value = {
        "fraud_probability": 0.85,
        "risk_level": "HIGH",
        "alert": True,
    }
    return predictor


@pytest.fixture
def client(mock_predictor):
    with patch("src.api.app.predictor", mock_predictor):
        from src.api.app import app
        yield TestClient(app)


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"


def test_predict(client):
    payload = {
        "transaction_features": {
            **{f"V{i}": 0.0 for i in range(1, 29)},
            "Amount": 100.0,
            "Time": 0.0,
        }
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "fraud_probability" in data
    assert "risk_level" in data
    assert "alert" in data
    assert "latency_ms" in data


def test_predict_batch(client):
    txn = {
        "transaction_features": {
            **{f"V{i}": 0.0 for i in range(1, 29)},
            "Amount": 50.0,
            "Time": 100.0,
        }
    }
    response = client.post("/predict/batch", json={"transactions": [txn, txn]})
    assert response.status_code == 200
    data = response.json()
    assert len(data) == 2


def test_predict_missing_model():
    with patch("src.api.app.predictor", None):
        from src.api.app import app
        client = TestClient(app)
        payload = {
            "transaction_features": {
                **{f"V{i}": 0.0 for i in range(1, 29)},
                "Amount": 100.0,
                "Time": 0.0,
            }
        }
        response = client.post("/predict", json=payload)
        assert response.status_code == 503
