"""Unified prediction interface – loads models, scores transactions, classifies risk."""

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import joblib
from tensorflow import keras

from src.utils.config_loader import load_config
from src.utils.logger import get_logger

log = get_logger(__name__)


class FraudPredictor:
    """Loads a trained model and provides real-time scoring + risk classification."""

    def __init__(self, config: Optional[dict] = None):
        self.cfg = config or load_config()
        self.models_dir = Path(self.cfg["paths"]["models_dir"])
        self.thresholds = self.cfg["risk_scoring"]["thresholds"]
        self._model: Optional[Any] = None
        self._scaler: Optional[Any] = None
        self._ae_threshold: Optional[float] = None

    def load_model(self, name: str = "xgboost") -> "FraudPredictor":
        path = self.models_dir / f"{name}.pkl"
        if path.exists():
            self._model = joblib.load(path)
            log.info(f"Loaded sklearn model from {path}")
        else:
            h5 = self.models_dir / f"{name}.h5"
            if h5.exists():
                self._model = keras.models.load_model(str(h5))
                log.info(f"Loaded Keras model from {h5}")
            else:
                raise FileNotFoundError(f"No model found for '{name}' in {self.models_dir}")
        return self

    def load_scaler(self, path: Optional[str] = None) -> "FraudPredictor":
        scaler_path = Path(path) if path else self.models_dir / "scaler.pkl"
        if scaler_path.exists():
            self._scaler = joblib.load(scaler_path)
            log.info(f"Scaler loaded from {scaler_path}")
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self._scaler is not None:
            X = self._scaler.transform(X)
        if hasattr(self._model, "predict_proba"):
            return self._model.predict_proba(X)[:, 1]
        return self._model.predict(X).flatten()

    def classify_risk(self, prob: float) -> str:
        if prob >= self.thresholds["high"]:
            return "HIGH"
        elif prob >= self.thresholds["medium"]:
            return "MEDIUM"
        elif prob >= self.thresholds["low"]:
            return "LOW"
        return "MINIMAL"

    def score_transaction(self, features: np.ndarray) -> Dict[str, Any]:
        if features.ndim == 1:
            features = features.reshape(1, -1)
        prob = float(self.predict_proba(features)[0])
        risk = self.classify_risk(prob)
        alert = prob >= self.cfg["risk_scoring"]["alert_threshold"]
        return {
            "fraud_probability": round(prob, 6),
            "risk_level": risk,
            "alert": alert,
        }
