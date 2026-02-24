"""FastAPI application – real-time fraud prediction endpoint."""

import time
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.models.predictor import FraudPredictor
from src.utils.config_loader import load_config
from src.utils.logger import get_logger

log = get_logger(__name__)

app = FastAPI(
    title="FraudShield AI",
    description="Enterprise Credit Card Fraud Intelligence Platform – Prediction API",
    version="1.0.0",
)

cfg = load_config()
app.add_middleware(
    CORSMiddleware,
    allow_origins=cfg["api"]["cors_origins"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

predictor: Optional[FraudPredictor] = None


@app.on_event("startup")
async def startup():
    global predictor
    predictor = FraudPredictor(cfg)
    predictor.load_model("xgboost").load_scaler()
    log.info("FraudShield API started – model loaded")


# ── Request / Response schemas ───────────────────────────────────

class TransactionRequest(BaseModel):
    transaction_features: Dict[str, float] = Field(
        ...,
        description="Feature dict with keys V1–V28, Amount, Time",
        json_schema_extra={
            "example": {
                "V1": -1.35, "V2": -0.07, "V3": 2.53, "V4": 1.38,
                "V5": -0.34, "V6": 0.46, "V7": 0.24, "V8": 0.10,
                "V9": 0.36, "V10": 0.09, "V11": -0.55, "V12": -0.62,
                "V13": -0.99, "V14": -0.31, "V15": 1.47, "V16": -0.47,
                "V17": 0.21, "V18": 0.03, "V19": 0.40, "V20": 0.25,
                "V21": -0.02, "V22": 0.28, "V23": -0.11, "V24": -0.34,
                "V25": 0.17, "V26": -0.01, "V27": 0.01, "V28": -0.19,
                "Amount": 149.62, "Time": 0.0,
            }
        },
    )


class PredictionResponse(BaseModel):
    fraud_probability: float
    risk_level: str
    alert: bool
    latency_ms: float


class BatchRequest(BaseModel):
    transactions: List[TransactionRequest]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


# ── Endpoints ────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(status="healthy", model_loaded=predictor is not None)


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: TransactionRequest):
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    start = time.perf_counter()
    features = _extract_features(request.transaction_features)
    result = predictor.score_transaction(features)
    latency = (time.perf_counter() - start) * 1000

    return PredictionResponse(
        fraud_probability=result["fraud_probability"],
        risk_level=result["risk_level"],
        alert=result["alert"],
        latency_ms=round(latency, 2),
    )


@app.post("/predict/batch", response_model=List[PredictionResponse])
async def predict_batch(request: BatchRequest):
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    responses = []
    for txn in request.transactions:
        start = time.perf_counter()
        features = _extract_features(txn.transaction_features)
        result = predictor.score_transaction(features)
        latency = (time.perf_counter() - start) * 1000
        responses.append(
            PredictionResponse(
                fraud_probability=result["fraud_probability"],
                risk_level=result["risk_level"],
                alert=result["alert"],
                latency_ms=round(latency, 2),
            )
        )
    return responses


def _extract_features(txn: Dict[str, float]) -> np.ndarray:
    ordered = [txn.get(f"V{i}", 0.0) for i in range(1, 29)]
    ordered.append(txn.get("Amount", 0.0))
    ordered.append(txn.get("Time", 0.0))
    return np.array(ordered)
