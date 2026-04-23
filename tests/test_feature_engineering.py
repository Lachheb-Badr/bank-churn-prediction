import pandas as pd
import pytest
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.feature_engineering import drop_id_column, apply_feature_engineering


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "customer_id": [1, 2, 3],
        "credit_score": [600, 700, 500],
        "country": ["France", "Germany", "Spain"],
        "gender": ["Male", "Female", "Male"],
        "age": [35, 45, 28],
        "tenure": [5, 3, 7],
        "balance": [50000.0, 0.0, 120000.0],
        "products_number": [2, 1, 3],
        "credit_card": [1, 0, 1],
        "active_member": [1, 1, 0],
        "estimated_salary": [60000.0, 80000.0, 45000.0],
        "churn": [0, 1, 0],
    })


def test_drop_id_column_removes_customer_id(sample_df):
    result = drop_id_column(sample_df)
    assert "customer_id" not in result.columns


def test_drop_id_column_preserves_other_columns(sample_df):
    result = drop_id_column(sample_df)
    expected_cols = [c for c in sample_df.columns if c != "customer_id"]
    assert list(result.columns) == expected_cols


def test_drop_id_column_no_op_when_absent(sample_df):
    df_no_id = sample_df.drop(columns=["customer_id"])
    result = drop_id_column(df_no_id)
    assert list(result.columns) == list(df_no_id.columns)


def test_apply_feature_engineering_drops_id(sample_df):
    result = apply_feature_engineering(sample_df)
    assert "customer_id" not in result.columns


def test_apply_feature_engineering_does_not_mutate_input(sample_df):
    original_cols = list(sample_df.columns)
    apply_feature_engineering(sample_df)
    assert list(sample_df.columns) == original_cols


def test_apply_feature_engineering_row_count_preserved(sample_df):
    result = apply_feature_engineering(sample_df)
    assert len(result) == len(sample_df)
