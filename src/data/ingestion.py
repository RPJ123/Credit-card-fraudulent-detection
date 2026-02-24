"""Data ingestion – batch and streaming loaders."""

from pathlib import Path
from typing import Optional

import pandas as pd

from src.utils.config_loader import load_config
from src.utils.helpers import reduce_memory
from src.utils.logger import get_logger

log = get_logger(__name__)


def load_raw_data(
    path: Optional[str | Path] = None, config: Optional[dict] = None
) -> pd.DataFrame:
    """Load the raw CSV credit-card dataset."""
    if config is None:
        config = load_config()
    if path is None:
        path = Path(config["paths"]["raw_data"])

    log.info(f"Loading raw data from {path}")
    df = pd.read_csv(path)
    df = reduce_memory(df)
    log.info(f"Loaded {len(df):,} rows  |  {df.shape[1]} columns")
    return df


def validate_schema(df: pd.DataFrame, config: Optional[dict] = None) -> bool:
    """Ensure required columns exist in the DataFrame."""
    if config is None:
        config = load_config()

    required = (
        config["data"]["feature_columns_pca"]
        + config["data"]["additional_features"]
        + [config["data"]["target_column"]]
    )
    missing = set(required) - set(df.columns)
    if missing:
        log.error(f"Schema validation failed – missing columns: {missing}")
        return False
    log.info("Schema validation passed")
    return True


def save_processed(df: pd.DataFrame, name: str, config: Optional[dict] = None) -> Path:
    """Persist a processed DataFrame to the processed directory."""
    if config is None:
        config = load_config()
    out_dir = Path(config["paths"]["processed_data"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{name}.parquet"
    df.to_parquet(out_path, index=False)
    log.info(f"Saved processed data → {out_path}")
    return out_path
