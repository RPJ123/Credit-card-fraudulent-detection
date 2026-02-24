"""Tests for the feature engineering module."""

import numpy as np
import pandas as pd
import pytest

from src.features.engineering import (
    add_time_features,
    add_amount_features,
    add_interaction_features,
    run_feature_pipeline,
)


@pytest.fixture
def sample_df():
    np.random.seed(42)
    n = 100
    data = {f"V{i}": np.random.randn(n) for i in range(1, 29)}
    data["Amount"] = np.abs(np.random.randn(n)) * 100
    data["Time"] = np.arange(n, dtype=float) * 100
    data["Class"] = 0
    return pd.DataFrame(data)


def test_add_time_features(sample_df):
    result = add_time_features(sample_df)
    assert "Hour" in result.columns
    assert "Hour_sin" in result.columns
    assert "Hour_cos" in result.columns
    assert result["Hour_sin"].between(-1, 1).all()


def test_add_amount_features(sample_df):
    result = add_amount_features(sample_df)
    assert "Amount_log" in result.columns
    assert "Amount_bin" in result.columns
    assert (result["Amount_log"] >= 0).all()


def test_add_interaction_features(sample_df):
    result = add_interaction_features(sample_df)
    assert "V1_x_V2" in result.columns
    assert "V14_x_V17" in result.columns


def test_pipeline_adds_all_features(sample_df):
    original_cols = len(sample_df.columns)
    result = run_feature_pipeline(sample_df)
    assert len(result.columns) > original_cols


def test_pipeline_no_side_effects(sample_df):
    original = sample_df.copy()
    run_feature_pipeline(sample_df)
    pd.testing.assert_frame_equal(sample_df, original)
