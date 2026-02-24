"""Feature engineering pipeline for transaction data."""

from typing import Optional

import numpy as np
import pandas as pd

from src.utils.config_loader import load_config
from src.utils.logger import get_logger

log = get_logger(__name__)


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive hour-of-day and a cyclical encoding from the Time column."""
    if "Time" not in df.columns:
        return df
    seconds_in_day = 86_400
    df = df.copy()
    df["Hour"] = (df["Time"] % seconds_in_day) / 3600
    df["Hour_sin"] = np.sin(2 * np.pi * df["Hour"] / 24)
    df["Hour_cos"] = np.cos(2 * np.pi * df["Hour"] / 24)
    log.info("Added time-based cyclical features")
    return df


def add_amount_features(df: pd.DataFrame) -> pd.DataFrame:
    """Log-transform and bin the Amount feature."""
    if "Amount" not in df.columns:
        return df
    df = df.copy()
    df["Amount_log"] = np.log1p(df["Amount"])
    df["Amount_bin"] = pd.qcut(df["Amount"], q=10, labels=False, duplicates="drop")
    log.info("Added Amount_log and Amount_bin features")
    return df


def add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create select interaction features among PCA components."""
    df = df.copy()
    if {"V1", "V2", "V3"}.issubset(df.columns):
        df["V1_x_V2"] = df["V1"] * df["V2"]
        df["V1_x_V3"] = df["V1"] * df["V3"]
    if {"V14", "V17"}.issubset(df.columns):
        df["V14_x_V17"] = df["V14"] * df["V17"]
    log.info("Added interaction features")
    return df


def run_feature_pipeline(
    df: pd.DataFrame, config: Optional[dict] = None
) -> pd.DataFrame:
    """Execute the full feature-engineering pipeline."""
    if config is None:
        config = load_config()
    df = add_time_features(df)
    df = add_amount_features(df)
    df = add_interaction_features(df)
    log.info(f"Feature pipeline complete – {df.shape[1]} total columns")
    return df
