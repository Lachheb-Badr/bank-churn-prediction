import pandas as pd


def drop_id_column(df, col):
    """Remove the customer identifier column if present."""
    if col in df.columns:
        return df.drop(columns=[col])
    return df


def apply_feature_engineering(df, col):
    """Apply all feature engineering steps to a copy of the raw dataframe."""
    df = df.copy()
    df = drop_id_column(df, col)
    return df
