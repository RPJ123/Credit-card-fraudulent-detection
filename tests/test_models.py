"""Tests for model building and risk scoring."""

import numpy as np
import pytest

from src.models.ml_models import get_model, evaluate_model
from src.models.predictor import FraudPredictor


def test_get_logistic_regression():
    model = get_model("logistic_regression", {"C": 1.0, "max_iter": 100})
    assert hasattr(model, "fit")
    assert hasattr(model, "predict_proba")


def test_get_random_forest():
    model = get_model("random_forest", {"n_estimators": 10, "random_state": 42})
    assert hasattr(model, "fit")


def test_get_xgboost():
    model = get_model("xgboost", {"n_estimators": 10, "random_state": 42})
    assert hasattr(model, "fit")


def test_get_unknown_model():
    with pytest.raises(ValueError, match="Unknown model type"):
        get_model("unknown_model")


def test_evaluate_model():
    model = get_model("logistic_regression", {"C": 1.0, "max_iter": 500})
    np.random.seed(42)
    X_train = np.random.randn(200, 5)
    y_train = (X_train[:, 0] > 0).astype(int)
    X_test = np.random.randn(50, 5)
    y_test = (X_test[:, 0] > 0).astype(int)

    model.fit(X_train, y_train)
    metrics = evaluate_model(model, X_test, y_test, "test_lr")

    assert "precision" in metrics
    assert "recall" in metrics
    assert "f1" in metrics
    assert 0 <= metrics["roc_auc"] <= 1


class TestFraudPredictor:
    def test_risk_classification(self):
        cfg = {
            "paths": {"models_dir": "models/"},
            "risk_scoring": {
                "thresholds": {"low": 0.3, "medium": 0.7, "high": 0.9},
                "alert_threshold": 0.7,
            },
        }
        predictor = FraudPredictor(config=cfg)
        assert predictor.classify_risk(0.95) == "HIGH"
        assert predictor.classify_risk(0.75) == "MEDIUM"
        assert predictor.classify_risk(0.5) == "LOW"
        assert predictor.classify_risk(0.1) == "MINIMAL"
