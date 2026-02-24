"""Traditional ML models – Logistic Regression, Random Forest, XGBoost."""

from typing import Any, Dict, Optional

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier

from src.utils.logger import get_logger

log = get_logger(__name__)


def build_logistic_regression(params: Dict[str, Any]) -> LogisticRegression:
    return LogisticRegression(**params)


def build_random_forest(params: Dict[str, Any]) -> RandomForestClassifier:
    return RandomForestClassifier(**params)


def build_xgboost(params: Dict[str, Any]) -> XGBClassifier:
    return XGBClassifier(use_label_encoder=False, **params)


_BUILDERS = {
    "logistic_regression": build_logistic_regression,
    "random_forest": build_random_forest,
    "xgboost": build_xgboost,
}


def get_model(model_type: str, params: Optional[Dict[str, Any]] = None) -> Any:
    builder = _BUILDERS.get(model_type)
    if builder is None:
        raise ValueError(f"Unknown model type: {model_type}. Choose from {list(_BUILDERS)}")
    return builder(params or {})


def evaluate_model(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_name: str = "model",
) -> Dict[str, float]:
    y_pred = model.predict(X_test)
    y_prob = (
        model.predict_proba(X_test)[:, 1]
        if hasattr(model, "predict_proba")
        else model.predict(X_test)
    )
    metrics = {
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_prob),
        "avg_precision": average_precision_score(y_test, y_prob),
    }
    log.info(f"\n{'='*50}\n{model_name} Evaluation\n{'='*50}")
    log.info(f"\n{classification_report(y_test, y_pred, target_names=['Legit', 'Fraud'])}")
    for k, v in metrics.items():
        log.info(f"  {k}: {v:.4f}")
    return metrics
