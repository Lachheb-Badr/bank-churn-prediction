"""
Preprocessing: train/test split and sklearn ColumnTransformer pipeline construction.
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from src.utils import NUMERIC_FEATURES, CATEGORICAL_FEATURES, TARGET


def split_features_target(df):
    """
    Separate features (X) and target (y) from the featured DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Engineered DataFrame produced by feature_engineering.py.

    Returns
    -------
    X : pd.DataFrame
    y : pd.Series
    """
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return X, y


def split_train_test(X, y, test_size = 0.2, random_state = 42):
    """
    Stratified train/test split with a fixed random seed.

    Parameters
    ----------
    X : pd.DataFrame
    y : pd.Series
    test_size : float
    random_state : int

    Returns
    -------
    X_train, X_test, y_train, y_test
    """
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


def build_preprocessor(
    num_features = NUMERIC_FEATURES,
    cat_features = CATEGORICAL_FEATURES,
) -> ColumnTransformer:
    """
    Build a ColumnTransformer with:
    - Numerical branch   : StandardScaler
    - Categorical branch : OneHotEncoder(drop='first')

    Parameters
    ----------
    num_features : list of numerical column names
    cat_features : list of categorical column names

    Returns
    -------
    ColumnTransformer (unfitted)
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_features),
            ("cat", OneHotEncoder(drop="first"), cat_features),
        ]
    )
    return preprocessor
