"""
src/explain.py – SHAP-based model explainability.

Generates:
  1. SHAP Summary Plot
     → Shows global feature importance: each dot is one prediction.
       Dots to the right push the prediction higher; dots to the left push it lower.
       Color shows feature value (red = high, blue = low).

  2. SHAP Dependence Plot (top feature)
     → Shows how a single feature's value affects the prediction.
       The x-axis is the feature value, y-axis is the SHAP value (impact).
       Color shows the interaction with another feature.

  3. Feature Importance Bar Chart
     → Shows the average absolute SHAP value for each feature.
       Higher bars mean the feature has a bigger impact on predictions overall.
"""

import os
import sys
import warnings

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
import joblib

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils import (
    setup_logging,
    MODEL_FILE,
    FEATURE_COLUMNS_FILE,
    PLOTS_DIR,
    OUTPUTS_DIR,
)

warnings.filterwarnings("ignore")
logger = setup_logging("explain")


def explain():
    """Generate SHAP explanations for the trained XGBoost model."""

    # ------------------------------------------------------------------
    # 1. Load model and test data
    # ------------------------------------------------------------------
    logger.info("Loading model and data ...")
    model = joblib.load(MODEL_FILE)
    feature_cols = joblib.load(FEATURE_COLUMNS_FILE)

    test_path = os.path.join(OUTPUTS_DIR, "processed_test.csv")
    try:
        test_df = pd.read_csv(test_path)
    except FileNotFoundError:
        logger.error("Test data not found! Run preprocess.py first.")
        sys.exit(1)

    X_test = test_df[feature_cols]

    # Use a sample for speed (SHAP on large datasets can be slow)
    sample_size = min(2000, len(X_test))
    X_sample = X_test.sample(n=sample_size, random_state=42)
    logger.info("Using %d samples for SHAP analysis.", sample_size)

    # ------------------------------------------------------------------
    # 2. Compute SHAP values using TreeExplainer
    # ------------------------------------------------------------------
    # TreeExplainer is optimized for tree-based models like XGBoost.
    # It computes exact SHAP values efficiently.
    logger.info("Computing SHAP values with TreeExplainer ...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    logger.info("SHAP values computed. Shape: %s", shap_values.shape)

    # ------------------------------------------------------------------
    # 3. SHAP Summary Plot
    # ------------------------------------------------------------------
    # What this plot means:
    # - Each row is a feature, ordered by importance (top = most important).
    # - Each dot represents one prediction.
    # - Horizontal position shows impact: right = pushes price UP, left = pushes price DOWN.
    # - Color shows feature value: RED = high value, BLUE = low value.
    # Example: If "Room_Charges_LKR" has red dots on the right, it means
    #   high room charges lead to higher predicted hospital bills.
    logger.info("Generating SHAP summary plot ...")

    fig, ax = plt.subplots(figsize=(12, 8))
    shap.summary_plot(shap_values, X_sample, show=False, plot_size=None)
    plt.title("SHAP Summary – How Each Feature Affects Hospital Price Prediction", fontsize=14, fontweight="bold")
    plt.xlabel("Impact on Predicted Hospital Bill (SHAP Value)", fontsize=12)
    plt.tight_layout()

    summary_path = os.path.join(PLOTS_DIR, "shap_summary.png")
    plt.savefig(summary_path, dpi=150, bbox_inches="tight")
    plt.close("all")
    logger.info("Saved: %s", summary_path)

    # ------------------------------------------------------------------
    # 4. Find the most important feature
    # ------------------------------------------------------------------
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    top_feature_idx = np.argmax(mean_abs_shap)
    top_feature_name = feature_cols[top_feature_idx]
    logger.info("Most important feature: '%s' (mean |SHAP| = %.2f)", top_feature_name, mean_abs_shap[top_feature_idx])

    # ------------------------------------------------------------------
    # 5. SHAP Dependence Plot (top feature)
    # ------------------------------------------------------------------
    # What this plot means:
    # - X-axis: the actual value of the most important feature.
    # - Y-axis: SHAP value = how much this feature pushed the prediction
    #   up or down for each individual prediction.
    # - Color: shows interaction with the feature that has the strongest
    #   interaction effect (auto-detected by SHAP).
    # This helps understand the relationship between the feature value
    # and its contribution to the prediction.
    logger.info("Generating SHAP dependence plot for '%s' ...", top_feature_name)

    fig, ax = plt.subplots(figsize=(10, 7))
    shap.dependence_plot(
        top_feature_idx,
        shap_values,
        X_sample,
        show=False,
        ax=ax,
    )
    ax.set_title(
        f"SHAP Dependence Plot – How '{top_feature_name}' Affects Hospital Price",
        fontsize=14, fontweight="bold"
    )
    ax.set_xlabel(f"{top_feature_name} (Feature Value)", fontsize=12)
    ax.set_ylabel("Impact on Predicted Hospital Bill (SHAP Value)", fontsize=12)
    plt.tight_layout()

    dep_path = os.path.join(PLOTS_DIR, "shap_dependence.png")
    fig.savefig(dep_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved: %s", dep_path)

    # ------------------------------------------------------------------
    # 6. Feature Importance Bar Chart
    # ------------------------------------------------------------------
    # What this plot means:
    # - Each bar shows the average absolute SHAP value for a feature.
    # - Taller bars mean the feature has a bigger overall impact on predictions.
    # - This is a global view: it shows which features matter most across
    #   all predictions, not just one.
    logger.info("Generating feature importance bar chart ...")

    importance_df = pd.DataFrame({
        "Feature": feature_cols,
        "Mean |SHAP Value|": mean_abs_shap,
    }).sort_values("Mean |SHAP Value|", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(
        importance_df["Feature"],
        importance_df["Mean |SHAP Value|"],
        color="#FF7043",
        edgecolor="white",
    )
    ax.set_xlabel("Average Impact on Predicted Hospital Bill\n(Mean Absolute SHAP Value)", fontsize=12)
    ax.set_ylabel("Feature", fontsize=12)
    ax.set_title("Feature Importance – Which Factors Affect Hospital Price Most?", fontsize=14, fontweight="bold")
    ax.tick_params(labelsize=11)
    plt.tight_layout()

    importance_path = os.path.join(PLOTS_DIR, "feature_importance.png")
    fig.savefig(importance_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved: %s", importance_path)

    # ------------------------------------------------------------------
    # Print summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("EXPLAINABILITY COMPLETE")
    print("=" * 60)
    print(f"  Most important feature: {top_feature_name}")
    print(f"  Plots saved to: {PLOTS_DIR}")
    print("  - shap_summary.png")
    print("  - shap_dependence.png")
    print("  - feature_importance.png")
    print("=" * 60)


if __name__ == "__main__":
    explain()
