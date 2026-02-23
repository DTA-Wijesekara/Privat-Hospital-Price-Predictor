"""
src/evaluate.py – Model evaluation: metrics and plots.

Metrics:
  - RMSE (Root Mean Squared Error)
  - MAE  (Mean Absolute Error)
  - R²   (Coefficient of Determination)

Plots:
  - Predicted vs Actual (scatter)
  - Residual histogram
"""

import os
import sys
import json
import warnings

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils import (
    setup_logging,
    MODEL_FILE,
    FEATURE_COLUMNS_FILE,
    METRICS_JSON,
    METRICS_CSV,
    PLOTS_DIR,
    OUTPUTS_DIR,
)

warnings.filterwarnings("ignore")
logger = setup_logging("evaluate")

# Set plot style
sns.set_theme(style="whitegrid", font_scale=1.2)
plt.rcParams["figure.figsize"] = (10, 7)


def evaluate():
    """Evaluate the trained model on the test set."""

    # ------------------------------------------------------------------
    # 1. Load model and test data
    # ------------------------------------------------------------------
    logger.info("Loading model from: %s", MODEL_FILE)
    model = joblib.load(MODEL_FILE)
    feature_cols = joblib.load(FEATURE_COLUMNS_FILE)

    test_path = os.path.join(OUTPUTS_DIR, "processed_test.csv")
    logger.info("Loading test data from: %s", test_path)

    try:
        test_df = pd.read_csv(test_path)
    except FileNotFoundError:
        logger.error("Test data not found! Run preprocess.py first.")
        sys.exit(1)

    target_col = [c for c in test_df.columns if c not in feature_cols][0]
    X_test = test_df[feature_cols]
    y_test = test_df[target_col]

    logger.info("Test samples: %d", len(X_test))

    # ------------------------------------------------------------------
    # 2. Predict
    # ------------------------------------------------------------------
    y_pred = model.predict(X_test)

    # ------------------------------------------------------------------
    # 3. Calculate metrics
    # ------------------------------------------------------------------
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    mae = float(mean_absolute_error(y_test, y_pred))
    r2 = float(r2_score(y_test, y_pred))

    metrics = {
        "RMSE": round(rmse, 2),
        "MAE": round(mae, 2),
        "R2_Score": round(r2, 4),
    }

    logger.info("Evaluation Metrics:")
    logger.info("  RMSE    : %.2f", rmse)
    logger.info("  MAE     : %.2f", mae)
    logger.info("  R² Score: %.4f", r2)

    # Save metrics as JSON
    with open(METRICS_JSON, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Saved metrics to: %s", METRICS_JSON)

    # Save metrics as CSV table
    metrics_df = pd.DataFrame([metrics])
    metrics_df.to_csv(METRICS_CSV, index=False)
    logger.info("Saved metrics table to: %s", METRICS_CSV)

    # ------------------------------------------------------------------
    # 4. Plot: Predicted vs Actual
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(y_test, y_pred, alpha=0.3, s=10, color="#2196F3", label="Predictions")

    # Perfect prediction line
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    ax.plot(
        [min_val, max_val], [min_val, max_val],
        "r--", linewidth=2, label="Perfect Prediction"
    )

    ax.set_xlabel("Actual Hospital Bill (LKR)", fontsize=14)
    ax.set_ylabel("Predicted Hospital Bill (LKR)", fontsize=14)
    ax.set_title("Predicted Hospital Price vs Actual Hospital Price", fontsize=16, fontweight="bold")
    ax.legend(fontsize=12)
    ax.tick_params(labelsize=12)

    plt.tight_layout()
    pred_vs_actual_path = os.path.join(PLOTS_DIR, "predicted_vs_actual.png")
    fig.savefig(pred_vs_actual_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved plot: %s", pred_vs_actual_path)

    # ------------------------------------------------------------------
    # 5. Plot: Residual Histogram
    # ------------------------------------------------------------------
    residuals = y_test - y_pred

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.hist(residuals, bins=60, color="#4CAF50", edgecolor="white", alpha=0.85)
    ax.axvline(x=0, color="red", linestyle="--", linewidth=2, label="Zero Error")

    ax.set_xlabel("Prediction Error (Actual − Predicted) in LKR", fontsize=14)
    ax.set_ylabel("Number of Predictions", fontsize=14)
    ax.set_title("Distribution of Prediction Errors (Residuals)", fontsize=16, fontweight="bold")
    ax.legend(fontsize=12)
    ax.tick_params(labelsize=12)

    plt.tight_layout()
    residual_path = os.path.join(PLOTS_DIR, "residual_histogram.png")
    fig.savefig(residual_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved plot: %s", residual_path)

    # ------------------------------------------------------------------
    # Print summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("EVALUATION COMPLETE")
    print("=" * 60)
    print(f"  RMSE     : {rmse:,.2f} LKR")
    print(f"  MAE      : {mae:,.2f} LKR")
    print(f"  R² Score : {r2:.4f}")
    print("-" * 60)
    print(f"  Plots saved to: {PLOTS_DIR}")
    print(f"  Metrics saved to: {METRICS_JSON}")
    print("=" * 60)


if __name__ == "__main__":
    evaluate()
