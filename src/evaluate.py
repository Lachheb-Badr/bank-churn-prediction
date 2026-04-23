"""
Evaluate the saved churn pipeline on the raw test set.

Usage
-----
    python src/evaluate.py
"""

import joblib
from sklearn.metrics import classification_report, confusion_matrix

from src.utils import SPLITS_PATH, MODEL_PATH


def evaluate():
    print("Loading splits …")
    X_train, X_test, y_train, y_test = joblib.load(SPLITS_PATH)

    print("Loading pipeline …")
    pipeline = joblib.load(MODEL_PATH)

    y_pred = pipeline.predict(X_test)

    print("\n── Classification Report ──────────────────────────")
    print(classification_report(y_test, y_pred))

    print("── Confusion Matrix ───────────────────────────────")
    print(confusion_matrix(y_test, y_pred))


if __name__ == "__main__":
    evaluate()
