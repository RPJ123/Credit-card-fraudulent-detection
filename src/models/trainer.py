"""Unified training orchestrator with MLflow tracking."""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import mlflow
import mlflow.sklearn
import mlflow.keras
import numpy as np

from src.models.ml_models import evaluate_model, get_model
from src.models.dl_models import (
    build_ann,
    build_autoencoder,
    train_ann,
    train_autoencoder,
)
from src.utils.config_loader import load_config
from src.utils.helpers import save_artifact, timer
from src.utils.logger import get_logger

log = get_logger(__name__)


class FraudModelTrainer:
    """Trains ML / DL models and logs everything to MLflow."""

    def __init__(self, config: Optional[dict] = None):
        self.cfg = config or load_config()
        self.models_dir = Path(self.cfg["paths"]["models_dir"])
        self.models_dir.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(self.cfg["paths"].get("mlruns_dir", "mlruns"))
        mlflow.set_experiment("FraudShield-AI")

    # ── ML models ────────────────────────────────────────────

    def train_ml(
        self,
        model_name: str,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
    ) -> Tuple[Any, Dict[str, float]]:
        model_cfg = self.cfg["models"][model_name]
        model = get_model(model_cfg["type"], model_cfg.get("params", {}))

        with mlflow.start_run(run_name=model_name):
            with timer(f"Training {model_name}"):
                model.fit(X_train, y_train)

            metrics = evaluate_model(model, X_test, y_test, model_name)
            mlflow.log_params(model_cfg.get("params", {}))
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(model, artifact_path=model_name)

            save_path = self.models_dir / f"{model_name}.pkl"
            save_artifact(model, save_path)

        return model, metrics

    # ── ANN ──────────────────────────────────────────────────

    def train_ann_model(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> Tuple[Any, Any]:
        ann_cfg = self.cfg["models"]["ann"]["params"]
        model = build_ann(
            input_dim=X_train.shape[1],
            hidden_layers=ann_cfg["hidden_layers"],
            dropout_rate=ann_cfg["dropout_rate"],
            learning_rate=ann_cfg["learning_rate"],
        )

        with mlflow.start_run(run_name="ann"):
            history = train_ann(
                model, X_train, y_train, X_val, y_val,
                epochs=ann_cfg["epochs"],
                batch_size=ann_cfg["batch_size"],
                patience=ann_cfg["early_stopping_patience"],
            )
            best_epoch = np.argmax(history.history["val_auc"])
            mlflow.log_params(ann_cfg)
            mlflow.log_metric("best_val_auc", history.history["val_auc"][best_epoch])
            model.save(str(self.models_dir / "ann_model.h5"))
            mlflow.keras.log_model(model, artifact_path="ann")

        return model, history

    # ── Autoencoder ──────────────────────────────────────────

    def train_autoencoder_model(
        self,
        X_train_legit: np.ndarray,
        X_val: np.ndarray,
    ) -> Tuple[Any, float]:
        ae_cfg = self.cfg["models"]["autoencoder"]["params"]
        model = build_autoencoder(
            input_dim=X_train_legit.shape[1],
            encoding_dim=ae_cfg["encoding_dim"],
            hidden_layers=ae_cfg["hidden_layers"],
            learning_rate=ae_cfg["learning_rate"],
        )

        with mlflow.start_run(run_name="autoencoder"):
            train_autoencoder(
                model, X_train_legit, X_val,
                epochs=ae_cfg["epochs"],
                batch_size=ae_cfg["batch_size"],
            )
            from src.models.dl_models import autoencoder_anomaly_scores
            scores = autoencoder_anomaly_scores(model, X_train_legit)
            threshold = float(np.percentile(scores, ae_cfg["threshold_percentile"]))
            mlflow.log_params(ae_cfg)
            mlflow.log_metric("threshold", threshold)
            model.save(str(self.models_dir / "autoencoder.h5"))
            mlflow.keras.log_model(model, artifact_path="autoencoder")

        log.info(f"Autoencoder threshold = {threshold:.6f}")
        return model, threshold
