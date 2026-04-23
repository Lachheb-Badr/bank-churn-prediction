import pandas as pd
import pytest
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.preprocessing import build_preprocessor, split_features_target
from src.utils import NUMERIC_FEATURES, CATEGORICAL_FEATURES


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "credit_score": [600, 700, 500, 650],
        "country": ["France", "Germany", "Spain", "France"],
        "gender": ["Male", "Female", "Male", "Female"],
        "age": [35, 45, 28, 52],
        "tenure": [5, 3, 7, 2],
        "balance": [50000.0, 0.0, 120000.0, 75000.0],
        "products_number": [2, 1, 3, 2],
        "credit_card": [1, 0, 1, 1],
        "active_member": [1, 1, 0, 0],
        "estimated_salary": [60000.0, 80000.0, 45000.0, 95000.0],
        "churn": [0, 1, 0, 1],
    })


def test_split_features_target_shapes(sample_df):
    X, y = split_features_target(sample_df)
    assert X.shape == (4, sample_df.shape[1] - 1)
    assert y.shape == (4,)


def test_split_features_target_no_churn_in_X(sample_df):
    X, _ = split_features_target(sample_df)
    assert "churn" not in X.columns


def test_split_features_target_y_values(sample_df):
    _, y = split_features_target(sample_df)
    assert set(y.unique()).issubset({0, 1})


def test_build_preprocessor_returns_column_transformer(sample_df):
    from sklearn.compose import ColumnTransformer
    preprocessor = build_preprocessor()
    assert isinstance(preprocessor, ColumnTransformer)


def test_preprocessor_fit_transform_shape(sample_df):
    X, _ = split_features_target(sample_df)
    preprocessor = build_preprocessor()
    X_t = preprocessor.fit_transform(X)
    # numeric cols + OHE encoded cats (country: 2, gender: 1, credit_card: 1, active_member: 1)
    expected_cols = len(NUMERIC_FEATURES) + 2 + 1 + 1 + 1
    assert X_t.shape == (4, expected_cols)


def test_preprocessor_does_not_alter_original_df(sample_df):
    X, _ = split_features_target(sample_df)
    original_values = X.copy()
    preprocessor = build_preprocessor()
    preprocessor.fit_transform(X)
    pd.testing.assert_frame_equal(X, original_values)
