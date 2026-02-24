"""General-purpose helper utilities."""

import json
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd

from src.utils.logger import get_logger

log = get_logger(__name__)


@contextmanager
def timer(label: str = "Block"):
    """Context manager that logs elapsed wall-clock time."""
    start = time.perf_counter()
    yield
    elapsed = time.perf_counter() - start
    log.info(f"{label} completed in {elapsed:.2f}s")


def save_artifact(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if str(path).endswith(".json"):
        with open(path, "w") as f:
            json.dump(obj, f, indent=2, default=str)
    else:
        joblib.dump(obj, path)
    log.info(f"Artifact saved → {path}")


def load_artifact(path: str | Path) -> Any:
    path = Path(path)
    if str(path).endswith(".json"):
        with open(path, "r") as f:
            return json.load(f)
    return joblib.load(path)


def reduce_memory(df: pd.DataFrame) -> pd.DataFrame:
    """Down-cast numeric columns to reduce DataFrame memory footprint."""
    for col in df.select_dtypes(include=["float"]).columns:
        df[col] = pd.to_numeric(df[col], downcast="float")
    for col in df.select_dtypes(include=["int"]).columns:
        df[col] = pd.to_numeric(df[col], downcast="integer")
    return df
