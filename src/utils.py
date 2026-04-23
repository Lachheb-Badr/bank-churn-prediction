from pathlib import Path

# Project root paths
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"

RAW_DATA_PATH = DATA_RAW_DIR / "bank_churn.csv"
FEATURED_DATA_PATH = DATA_PROCESSED_DIR / "bank_churn_featured.csv"
SPLITS_PATH = DATA_PROCESSED_DIR / "splits.joblib"
MODEL_PATH = MODELS_DIR / "churn_model.joblib"

# Feature lists
TARGET = "churn"
ID_COL = "customer_id"

NUMERIC_FEATURES = [
    "credit_score",
    "age",
    "tenure",
    "balance",
    "products_number",
    "estimated_salary",
]

CATEGORICAL_FEATURES = [
    "country",
    "gender",
    "credit_card",
    "active_member",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
