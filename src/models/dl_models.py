"""Deep Learning models – ANN classifier and Autoencoder for anomaly detection."""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks

from src.utils.logger import get_logger

log = get_logger(__name__)


# ── ANN Fraud Classifier ────────────────────────────────────────────────────

def build_ann(
    input_dim: int,
    hidden_layers: List[int] = (128, 64, 32),
    dropout_rate: float = 0.3,
    learning_rate: float = 0.001,
) -> keras.Model:
    model = keras.Sequential(name="FraudANN")
    model.add(layers.Input(shape=(input_dim,)))
    for units in hidden_layers:
        model.add(layers.Dense(units, activation="relu"))
        model.add(layers.BatchNormalization())
        model.add(layers.Dropout(dropout_rate))
    model.add(layers.Dense(1, activation="sigmoid"))

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
            keras.metrics.AUC(name="auc", curve="PR"),
        ],
    )
    log.info(f"ANN built: layers={hidden_layers}, dropout={dropout_rate}")
    return model


def train_ann(
    model: keras.Model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 50,
    batch_size: int = 2048,
    patience: int = 5,
    class_weight: Optional[Dict[int, float]] = None,
) -> keras.callbacks.History:
    cb = [
        callbacks.EarlyStopping(
            monitor="val_auc", mode="max", patience=patience, restore_best_weights=True
        ),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3),
    ]
    if class_weight is None:
        n_neg = int((y_train == 0).sum())
        n_pos = int((y_train == 1).sum())
        class_weight = {0: 1.0, 1: n_neg / max(n_pos, 1)}

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weight,
        callbacks=cb,
        verbose=1,
    )
    log.info("ANN training complete")
    return history


# ── Autoencoder for Anomaly Detection ────────────────────────────────────────

def build_autoencoder(
    input_dim: int,
    encoding_dim: int = 14,
    hidden_layers: List[int] = (64, 32),
    learning_rate: float = 0.001,
) -> keras.Model:
    encoder_layers = list(hidden_layers)
    decoder_layers = list(reversed(hidden_layers))

    inp = layers.Input(shape=(input_dim,))
    x = inp
    for units in encoder_layers:
        x = layers.Dense(units, activation="relu")(x)
    x = layers.Dense(encoding_dim, activation="relu", name="bottleneck")(x)
    for units in decoder_layers:
        x = layers.Dense(units, activation="relu")(x)
    out = layers.Dense(input_dim, activation="linear")(x)

    model = keras.Model(inp, out, name="FraudAutoencoder")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
    )
    log.info(f"Autoencoder built: encoding_dim={encoding_dim}, arch={encoder_layers}")
    return model


def train_autoencoder(
    model: keras.Model,
    X_train_legit: np.ndarray,
    X_val: np.ndarray,
    epochs: int = 100,
    batch_size: int = 512,
    patience: int = 5,
) -> keras.callbacks.History:
    """Train only on legitimate transactions so fraud appears as high-error anomalies."""
    cb = [
        callbacks.EarlyStopping(
            monitor="val_loss", patience=patience, restore_best_weights=True
        ),
    ]
    history = model.fit(
        X_train_legit, X_train_legit,
        validation_data=(X_val, X_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=cb,
        verbose=1,
    )
    log.info("Autoencoder training complete")
    return history


def autoencoder_anomaly_scores(
    model: keras.Model, X: np.ndarray
) -> np.ndarray:
    """Compute per-sample reconstruction error as anomaly score."""
    X_pred = model.predict(X, verbose=0)
    mse = np.mean((X - X_pred) ** 2, axis=1)
    return mse


def autoencoder_predict(
    model: keras.Model,
    X: np.ndarray,
    threshold: float,
) -> Tuple[np.ndarray, np.ndarray]:
    scores = autoencoder_anomaly_scores(model, X)
    predictions = (scores > threshold).astype(int)
    return predictions, scores
