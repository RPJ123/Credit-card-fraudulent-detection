"""SHAP-based explainability engine for fraud predictions."""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import shap

from src.utils.logger import get_logger

log = get_logger(__name__)


class ExplainabilityEngine:
    """Wraps SHAP to provide feature-attribution explanations."""

    def __init__(self, model: Any, max_samples: int = 1000, top_features: int = 10):
        self.model = model
        self.max_samples = max_samples
        self.top_features = top_features
        self._explainer: Optional[shap.Explainer] = None

    def fit(self, X_background: pd.DataFrame | np.ndarray) -> "ExplainabilityEngine":
        if hasattr(self.model, "predict_proba"):
            bg = shap.sample(X_background, min(self.max_samples, len(X_background)))
            self._explainer = shap.KernelExplainer(self.model.predict_proba, bg)
        else:
            self._explainer = shap.Explainer(self.model, X_background)
        log.info("SHAP explainer fitted on background data")
        return self

    def explain(self, X: pd.DataFrame | np.ndarray) -> Dict[str, Any]:
        if self._explainer is None:
            raise RuntimeError("Call .fit() before .explain()")
        shap_values = self._explainer.shap_values(X)

        if isinstance(shap_values, list):
            values = shap_values[1]
        else:
            values = shap_values

        if isinstance(X, pd.DataFrame):
            feature_names = X.columns.tolist()
        else:
            feature_names = [f"feature_{i}" for i in range(X.shape[1])]

        explanations = []
        for i in range(len(X)):
            row_vals = values[i]
            sorted_idx = np.argsort(np.abs(row_vals))[::-1][: self.top_features]
            top = [
                {"feature": feature_names[j], "shap_value": float(row_vals[j])}
                for j in sorted_idx
            ]
            explanations.append(
                {
                    "top_features": top,
                    "reason_codes": [f["feature"] for f in top[:3]],
                }
            )
        return {"explanations": explanations, "shap_values": values}

    def explain_single(self, x: pd.DataFrame | np.ndarray) -> Dict[str, Any]:
        if x.ndim == 1:
            x = x.reshape(1, -1) if isinstance(x, np.ndarray) else x.to_frame().T
        result = self.explain(x)
        return result["explanations"][0]
