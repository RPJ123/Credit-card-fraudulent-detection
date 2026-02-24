"""Tests for the data preprocessing module."""

import numpy as np
import pandas as pd
import pytest

from src.data.preprocessing import handle_missing, scale_features, handle_imbalance, build_splits


@pytest.fixture
def sample_df():
    np.random.seed(42)
    n = 1000
    data = {f"V{i}": np.random.randn(n) for i in range(1, 29)}
    data["Amount"] = np.abs(np.random.randn(n)) * 100
    data["Time"] = np.arange(n, dtype=float)
    data["Class"] = np.zeros(n, dtype=int)
    data["Class"][:10] = 1
    return pd.DataFrame(data)


@pytest.fixture
def config():
    return {
        "data": {
            "target_column": "Class",
            "feature_columns_pca": [f"V{i}" for i in range(1, 29)],
            "additional_features": ["Amount", "Time"],
            "test_size": 0.2,
            "random_state": 42,
            "scaling_method": "standard",
        },
        "imbalance": {
            "strategy": "smote",
            "smote_ratio": 0.5,
            "random_state": 42,
        },
    }


def test_handle_missing_no_nulls(sample_df):
    result = handle_missing(sample_df)
    assert result.isnull().sum().sum() == 0


def test_handle_missing_with_nulls(sample_df):
    sample_df.loc[0, "V1"] = np.nan
    sample_df.loc[5, "Amount"] = np.nan
    result = handle_missing(sample_df)
    assert result.isnull().sum().sum() == 0


def test_scale_features(sample_df):
    X_train = sample_df.iloc[:800][[f"V{i}" for i in range(1, 29)] + ["Amount", "Time"]]
    X_test = sample_df.iloc[800:][[f"V{i}" for i in range(1, 29)] + ["Amount", "Time"]]
    X_train_s, X_test_s = scale_features(X_train, X_test, method="standard")
    assert X_train_s.shape == X_train.shape
    assert X_test_s.shape == X_test.shape
    assert abs(X_train_s.mean()) < 0.1


def test_scale_features_invalid_method(sample_df):
    X = sample_df[[f"V{i}" for i in range(1, 29)]]
    with pytest.raises(ValueError, match="Unknown scaling method"):
        scale_features(X, X, method="invalid")


def test_handle_imbalance(sample_df, config):
    X = sample_df[[f"V{i}" for i in range(1, 29)]].values
    y = sample_df["Class"].values
    X_res, y_res = handle_imbalance(X, y, strategy="smote", config=config)
    assert len(X_res) > len(X)
    assert y_res.mean() > y.mean()


def test_build_splits(sample_df, config):
    X_train, X_test, y_train, y_test = build_splits(sample_df, config=config)
    assert len(X_train) + len(X_test) == len(sample_df)
    assert len(X_train) == pytest.approx(800, abs=5)
