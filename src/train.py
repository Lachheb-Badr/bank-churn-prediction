"""
Train the bank churn model from the splits produced by notebook 04.

Pipeline
--------
  1. Loads data/processed/splits.joblib
  2. Tunes candidates with RandomizedSearchCV
  3. Wraps best estimator in a full sklearn Pipeline (preprocessor + model)
  4. Saves models/churn_model.joblib  ← full pipeline, ready for raw input

Usage
-----
    python src/train.py
"""

import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.utils import SPLITS_PATH, MODEL_PATH, MODELS_DIR
from src.preprocessing import build_preprocessor


def step_training(X_train, y_train):
    """
    Tune candidates on raw (untransformed) X_train, wrap the best estimator
    in a full Pipeline (preprocessor + model), fit on the full training set,
    and save to disk.

    Parameters
    ----------
    X_train : pd.DataFrame  (raw, unscaled)
    y_train : pd.Series

    Returns
    -------
    full_pipeline : fitted sklearn Pipeline
    """
    print("Model training :")
    candidates = {
        "logistic_regression": (
            LogisticRegression(class_weight="balanced", max_iter=1000),
            {"model__C": np.logspace(-4, 4, 50), "model__solver": ["liblinear"]},
        ),
        "random_forest": (
            RandomForestClassifier(class_weight="balanced", random_state=42),
            {
                "model__n_estimators": [100, 200, 300, 500],
                "model__max_depth": [None, 5, 10, 20, 30],
                "model__min_samples_split": [2, 5, 10],
                "model__min_samples_leaf": [1, 2, 4],
                "model__max_features": ["sqrt", "log2"],
            },
        ),
        "xgboost": (
            XGBClassifier(random_state=42, eval_metric="logloss"),
            {
                "model__n_estimators": [100, 200, 300, 500],
                "model__max_depth": [5, 10, 20, 30],
                "model__learning_rate": [0.01, 0.05, 0.1],
                "model__subsample": [0.7, 0.8, 1.0],
                "model__colsample_bytree": [0.7, 0.8, 1.0],
            },
        ),
    }

    best_score = -1
    best_estimator = None

    for name, (estimator, param_dist) in candidates.items():
        print(f"  Tuning {name} …")
        pipeline = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", estimator),
        ])
        search = RandomizedSearchCV(
            pipeline,
            param_distributions=param_dist,
            n_iter=30,
            scoring="f1",
            cv=5,
            n_jobs=-1,
            random_state=42,
        )
        search.fit(X_train, y_train)
        print(f"    CV F1 = {search.best_score_:.4f}")

        if search.best_score_ > best_score:
            best_score = search.best_score_
            best_estimator = search.best_estimator_
            best_name = name

    print(f"\n  Selected: {best_name}  (CV F1 = {best_score:.4f})")

    # Refit the best full pipeline on the entire training set
    best_estimator.fit(X_train, y_train)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_estimator, MODEL_PATH)
    print("Full pipeline saved")
    return best_estimator


def train():
    print("── Loading splits")
    if not SPLITS_PATH.exists():
        raise FileNotFoundError(
            f"Splits not found at {SPLITS_PATH}. "
            "Please run notebook 04_preprocessing first."
        )
    X_train, X_test, y_train, y_test = joblib.load(SPLITS_PATH)
    print(f"  Train : {X_train.shape}  |  Test : {X_test.shape}")

    full_pipeline = step_training(X_train, y_train)
    return full_pipeline, X_test, y_test


if __name__ == "__main__":
    train()
