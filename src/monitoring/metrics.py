"""Model performance metrics tracking and comparison."""

from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.utils.logger import get_logger

log = get_logger(__name__)


def compute_fraud_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray
) -> Dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "avg_precision": average_precision_score(y_true, y_prob),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
        "false_positive_rate": fp / max(fp + tn, 1),
    }


def find_optimal_threshold(
    y_true: np.ndarray, y_prob: np.ndarray, beta: float = 1.0
) -> Dict[str, float]:
    """Find the probability threshold that maximizes F-beta score."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    fbeta = (
        (1 + beta**2) * precision * recall / (beta**2 * precision + recall + 1e-9)
    )
    best_idx = np.argmax(fbeta[:-1])
    return {
        "optimal_threshold": float(thresholds[best_idx]),
        "precision_at_threshold": float(precision[best_idx]),
        "recall_at_threshold": float(recall[best_idx]),
        "fbeta_at_threshold": float(fbeta[best_idx]),
    }


def compare_models(results: Dict[str, Dict[str, float]]) -> str:
    """Pretty-print a model comparison table."""
    header = f"{'Model':<25} {'Precision':>10} {'Recall':>10} {'F1':>10} {'AUC-PR':>10}"
    lines = [header, "-" * len(header)]
    for name, m in results.items():
        lines.append(
            f"{name:<25} {m['precision']:>10.4f} {m['recall']:>10.4f} "
            f"{m['f1']:>10.4f} {m['avg_precision']:>10.4f}"
        )
    table = "\n".join(lines)
    log.info(f"\n{table}")
    return table
