"""Tests for monitoring metrics utilities."""

import numpy as np
import pytest

from src.monitoring.metrics import compute_fraud_metrics, find_optimal_threshold, compare_models


def test_compute_fraud_metrics():
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_pred = np.array([0, 0, 1, 1, 1, 0])
    y_prob = np.array([0.1, 0.2, 0.6, 0.9, 0.8, 0.4])
    metrics = compute_fraud_metrics(y_true, y_pred, y_prob)

    assert "precision" in metrics
    assert "recall" in metrics
    assert "f1" in metrics
    assert "true_positives" in metrics
    assert metrics["true_positives"] == 2
    assert metrics["false_positives"] == 1
    assert metrics["false_negatives"] == 1


def test_find_optimal_threshold():
    np.random.seed(42)
    y_true = np.array([0] * 100 + [1] * 10)
    y_prob = np.concatenate([np.random.uniform(0, 0.5, 100), np.random.uniform(0.5, 1, 10)])
    result = find_optimal_threshold(y_true, y_prob)

    assert "optimal_threshold" in result
    assert 0 < result["optimal_threshold"] < 1


def test_compare_models():
    results = {
        "ModelA": {"precision": 0.9, "recall": 0.85, "f1": 0.87, "roc_auc": 0.95, "avg_precision": 0.88},
        "ModelB": {"precision": 0.8, "recall": 0.90, "f1": 0.85, "roc_auc": 0.92, "avg_precision": 0.84},
    }
    table = compare_models(results)
    assert "ModelA" in table
    assert "ModelB" in table
