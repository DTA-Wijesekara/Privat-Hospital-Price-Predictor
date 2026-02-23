"""
src/train.py – XGBoost model training with RandomizedSearchCV.

Why RandomizedSearchCV?
  - XGBoost has many hyperparameters; GridSearchCV is too expensive.
  - RandomizedSearchCV samples a fixed number of parameter combinations,
    giving a good trade-off between tuning quality and compute time.
  - We use early stopping on the validation set to prevent overfitting.
"""

import os
import sys
import argparse
import warnings

import pandas as pd
import numpy as np
from sklearn.model_selection import RandomizedSearchCV
from xgboost import XGBRegressor
import joblib

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils import setup_logging, detect_target_column, MODEL_FILE, FEATURE_COLUMNS_FILE

warnings.filterwarnings("ignore")
logger = setup_logging("train")


def train_model(data_path: str):
    """Train XGBoost regressor with hyperparameter tuning."""

    # ------------------------------------------------------------------
    # 1. Load processed data splits
    # ------------------------------------------------------------------
    train_path = data_path.replace(".csv", "_train.csv")
    val_path = data_path.replace(".csv", "_val.csv")

    logger.info("Loading training data from: %s", train_path)
    logger.info("Loading validation data from: %s", val_path)

    try:
        train_df = pd.read_csv(train_path)
        val_df = pd.read_csv(val_path)
    except FileNotFoundError as e:
        logger.error("Data files not found: %s", e)
        logger.error("Run preprocess.py first!")
        sys.exit(1)

    # Load feature columns
    feature_cols = joblib.load(FEATURE_COLUMNS_FILE)
    target_col = [c for c in train_df.columns if c not in feature_cols][0]

    logger.info("Target column: '%s'", target_col)
    logger.info("Number of features: %d", len(feature_cols))

    X_train = train_df[feature_cols]
    y_train = train_df[target_col]
    X_val = val_df[feature_cols]
    y_val = val_df[target_col]

    # ------------------------------------------------------------------
    # 2. Define hyperparameter search space
    # ------------------------------------------------------------------
    # Justification for each parameter range:
    # - n_estimators: more trees = more capacity, early stopping prevents overfitting
    # - max_depth: controls tree complexity (3-10 is typical range)
    # - learning_rate: smaller = more conservative, needs more trees
    # - subsample: row sampling to reduce overfitting
    # - colsample_bytree: feature sampling per tree
    # - reg_alpha (L1) & reg_lambda (L2): regularization terms
    param_distributions = {
        "n_estimators": [100, 200, 300, 500, 700, 1000],
        "max_depth": [3, 4, 5, 6, 7, 8, 10],
        "learning_rate": [0.01, 0.02, 0.05, 0.1, 0.15, 0.2],
        "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
        "reg_alpha": [0, 0.01, 0.1, 0.5, 1.0],
        "reg_lambda": [0.5, 1.0, 1.5, 2.0, 3.0],
        "min_child_weight": [1, 3, 5, 7],
    }

    # ------------------------------------------------------------------
    # 3. RandomizedSearchCV
    # ------------------------------------------------------------------
    logger.info("Starting RandomizedSearchCV (20 iterations, 3-fold CV) ...")
    print("\n" + "=" * 60)
    print("HYPERPARAMETER TUNING")
    print("=" * 60)

    base_model = XGBRegressor(
        objective="reg:squarederror",
        random_state=42,
        verbosity=0,
        n_jobs=-1,
    )

    search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=param_distributions,
        n_iter=20,           # 20 random combinations
        scoring="neg_root_mean_squared_error",
        cv=3,
        random_state=42,
        verbose=1,
        n_jobs=-1,
    )

    search.fit(X_train, y_train)

    best_params = search.best_params_
    logger.info("Best hyperparameters found:")
    for k, v in best_params.items():
        logger.info("  %s: %s", k, v)
        print(f"  {k}: {v}")

    print(f"\nBest CV RMSE: {-search.best_score_:.2f}")

    # ------------------------------------------------------------------
    # 4. Retrain with best params + early stopping on validation set
    # ------------------------------------------------------------------
    logger.info("Retraining with best params + early stopping ...")

    final_model = XGBRegressor(
        **best_params,
        objective="reg:squarederror",
        random_state=42,
        verbosity=0,
        n_jobs=-1,
        early_stopping_rounds=30,
    )

    final_model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )

    best_iteration = final_model.best_iteration
    logger.info("Best iteration (early stopping): %d", best_iteration)
    print(f"Early stopping best iteration: {best_iteration}")

    # ------------------------------------------------------------------
    # 5. Save model
    # ------------------------------------------------------------------
    joblib.dump(final_model, MODEL_FILE)
    logger.info("Model saved to: %s", MODEL_FILE)

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"  Model saved to: {MODEL_FILE}")
    print(f"  Best iteration: {best_iteration}")
    print("=" * 60)


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train XGBoost model.")
    parser.add_argument(
        "--data",
        type=str,
        required=True,
        help="Path to processed CSV (base name, e.g. outputs/processed.csv).",
    )
    args = parser.parse_args()
    train_model(args.data)
