"""Data preprocessing – scaling, imputation, and imbalance handling."""

from typing import Optional, Tuple

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE, ADASYN
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from src.utils.config_loader import load_config
from src.utils.helpers import save_artifact
from src.utils.logger import get_logger

log = get_logger(__name__)

_SCALERS = {
    "standard": StandardScaler,
    "minmax": MinMaxScaler,
    "robust": RobustScaler,
}


def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    missing_count = df.isnull().sum().sum()
    if missing_count > 0:
        log.warning(f"Found {missing_count} missing values – filling with median")
        df = df.fillna(df.median(numeric_only=True))
    else:
        log.info("No missing values detected")
    return df


def scale_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    method: str = "standard",
    save_path: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    scaler_cls = _SCALERS.get(method)
    if scaler_cls is None:
        raise ValueError(f"Unknown scaling method: {method}. Choose from {list(_SCALERS)}")
    scaler = scaler_cls()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    if save_path:
        save_artifact(scaler, save_path)
    log.info(f"Features scaled with {method}")
    return X_train_scaled, X_test_scaled


def handle_imbalance(
    X: np.ndarray, y: np.ndarray, strategy: str = "smote", config: Optional[dict] = None
) -> Tuple[np.ndarray, np.ndarray]:
    if config is None:
        config = load_config()
    rs = config["imbalance"]["random_state"]

    if strategy == "smote":
        sampler = SMOTE(sampling_strategy=config["imbalance"]["smote_ratio"], random_state=rs)
    elif strategy == "adasyn":
        sampler = ADASYN(random_state=rs)
    elif strategy == "class_weight":
        log.info("Class-weight strategy selected – no resampling applied")
        return X, y
    else:
        raise ValueError(f"Unknown imbalance strategy: {strategy}")

    X_res, y_res = sampler.fit_resample(X, y)
    log.info(
        f"Imbalance handled ({strategy}): {len(X)} → {len(X_res)} samples  "
        f"| fraud ratio = {y_res.mean():.4f}"
    )
    return X_res, y_res


def build_splits(
    df: pd.DataFrame, config: Optional[dict] = None
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create train/test split from a cleaned DataFrame."""
    if config is None:
        config = load_config()
    target = config["data"]["target_column"]
    features = config["data"]["feature_columns_pca"] + config["data"]["additional_features"]
    X = df[features]
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config["data"]["test_size"],
        random_state=config["data"]["random_state"],
        stratify=y,
    )
    log.info(
        f"Train/test split: train={len(X_train):,}  test={len(X_test):,}  "
        f"fraud_rate_train={y_train.mean():.4f}  fraud_rate_test={y_test.mean():.4f}"
    )
    return X_train, X_test, y_train, y_test
