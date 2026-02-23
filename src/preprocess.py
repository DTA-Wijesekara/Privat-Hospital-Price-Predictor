"""
src/preprocess.py – Data preprocessing pipeline.

Steps:
  1. Load CSV dataset
  2. Auto-detect target column
  3. Clean currency values (Rs, commas, Lakh, Mn → numeric)
  4. Handle missing values
  5. Feature engineering (date features, categorical encoding, scaling)
  6. Train / Validation / Test split (70 / 15 / 15)
  7. Save processed data and fitted encoders
"""

import os
import sys
import argparse
import warnings

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib

# Add parent directory so we can import utils
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils import (
    setup_logging,
    detect_target_column,
    clean_currency_column,
    MODELS_DIR,
    OUTPUTS_DIR,
    ENCODERS_FILE,
    SCALER_FILE,
    FEATURE_COLUMNS_FILE,
    COLUMN_INFO_FILE,
)

warnings.filterwarnings("ignore")
logger = setup_logging("preprocess")


# ---------------------------------------------------------------------------
# Feature Engineering
# ---------------------------------------------------------------------------
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create new features from existing columns."""

    # --- Date features ---
    for date_col in ["Admission_Date", "Discharge_Date"]:
        if date_col in df.columns:
            df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    if "Admission_Date" in df.columns:
        df["Admission_DayOfWeek"] = df["Admission_Date"].dt.dayofweek  # 0=Mon
        df["Admission_Month"] = df["Admission_Date"].dt.month
        logger.info("Extracted Admission_DayOfWeek and Admission_Month.")

    # Compute length of stay from dates if the column doesn't exist yet
    if (
        "Length_of_Stay_Days" not in df.columns
        and "Admission_Date" in df.columns
        and "Discharge_Date" in df.columns
    ):
        df["Length_of_Stay_Days"] = (
            df["Discharge_Date"] - df["Admission_Date"]
        ).dt.days
        logger.info("Computed Length_of_Stay_Days from date columns.")

    # Drop raw date and ID columns (not useful for regression)
    drop_cols = [
        "Admission_ID",
        "Admission_Date",
        "Discharge_Date",
        "Hospital_ID",
        "Doctor_ID",
    ]
    existing_drops = [c for c in drop_cols if c in df.columns]
    df.drop(columns=existing_drops, inplace=True)
    logger.info("Dropped columns: %s", existing_drops)

    return df


# ---------------------------------------------------------------------------
# Main Preprocessing
# ---------------------------------------------------------------------------
def preprocess(input_path: str, output_path: str):
    """Run the full preprocessing pipeline."""

    # ------------------------------------------------------------------
    # 1. Load CSV
    # ------------------------------------------------------------------
    logger.info("Loading dataset from: %s", input_path)
    try:
        df = pd.read_csv(input_path)
    except Exception as e:
        logger.error("Failed to load CSV: %s", e)
        sys.exit(1)

    logger.info("Dataset shape: %s", df.shape)
    logger.info("Columns: %s", df.columns.tolist())

    # ------------------------------------------------------------------
    # 2. Detect target column
    # ------------------------------------------------------------------
    target_col = detect_target_column(df.columns.tolist())
    logger.info("Using target column: '%s'", target_col)

    # ------------------------------------------------------------------
    # 3. Clean currency values (defensive – handles Rs, Lakh, Mn)
    # ------------------------------------------------------------------
    # Clean the target column
    df[target_col] = clean_currency_column(df[target_col])

    # Clean other cost columns that might have currency formatting
    cost_columns = [
        c for c in df.columns
        if any(kw in c.lower() for kw in ["cost", "charge", "fee", "bill"])
        and c != target_col
    ]
    for col in cost_columns:
        df[col] = clean_currency_column(df[col])
        logger.info("Cleaned currency column: '%s'", col)

    # Drop rows where target is NaN after cleaning
    before = len(df)
    df.dropna(subset=[target_col], inplace=True)
    dropped = before - len(df)
    if dropped > 0:
        logger.warning("Dropped %d rows with NaN target values.", dropped)

    # ------------------------------------------------------------------
    # 4. Handle missing values
    # ------------------------------------------------------------------
    # Fill categorical nulls with 'None'
    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
    for col in cat_cols:
        null_count = df[col].isnull().sum()
        if null_count > 0:
            df[col].fillna("None", inplace=True)
            logger.info("Filled %d nulls in '%s' with 'None'.", null_count, col)

    # Fill numeric nulls with median
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in num_cols:
        null_count = df[col].isnull().sum()
        if null_count > 0:
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)
            logger.info("Filled %d nulls in '%s' with median (%.2f).", null_count, col, median_val)

    # ------------------------------------------------------------------
    # 5. Feature engineering
    # ------------------------------------------------------------------
    df = engineer_features(df)

    # ------------------------------------------------------------------
    # 6. Encode categorical features
    # ------------------------------------------------------------------
    # Re-identify categorical columns after feature engineering
    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
    label_encoders = {}

    # Store original unique values for Streamlit UI
    column_info = {}
    for col in cat_cols:
        column_info[col] = sorted(df[col].unique().tolist())

    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le
        logger.info("Label-encoded '%s' (%d classes).", col, len(le.classes_))

    # Save encoders
    joblib.dump(label_encoders, ENCODERS_FILE)
    logger.info("Saved label encoders to: %s", ENCODERS_FILE)

    # Save column info for Streamlit
    joblib.dump(column_info, COLUMN_INFO_FILE)
    logger.info("Saved column info to: %s", COLUMN_INFO_FILE)

    # ------------------------------------------------------------------
    # 7. Normalize numeric features (exclude target)
    # ------------------------------------------------------------------
    feature_cols = [c for c in df.columns if c != target_col]
    numeric_feature_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()

    scaler = StandardScaler()
    df[numeric_feature_cols] = scaler.fit_transform(df[numeric_feature_cols])
    logger.info("Scaled %d numeric features.", len(numeric_feature_cols))

    # Save scaler and feature column order
    joblib.dump(scaler, SCALER_FILE)
    joblib.dump(feature_cols, FEATURE_COLUMNS_FILE)
    logger.info("Saved scaler to: %s", SCALER_FILE)
    logger.info("Saved feature columns to: %s", FEATURE_COLUMNS_FILE)

    # ------------------------------------------------------------------
    # 8. Train / Validation / Test split (70 / 15 / 15)
    # ------------------------------------------------------------------
    X = df[feature_cols]
    y = df[target_col]

    # First split: 70% train, 30% temp
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=42
    )
    # Second split: 50/50 of temp → 15% val, 15% test
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42
    )

    logger.info("Train: %d | Validation: %d | Test: %d", len(X_train), len(X_val), len(X_test))

    # ------------------------------------------------------------------
    # 9. Save processed datasets
    # ------------------------------------------------------------------
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)

    train_df = pd.concat([X_train, y_train], axis=1)
    val_df = pd.concat([X_val, y_val], axis=1)
    test_df = pd.concat([X_test, y_test], axis=1)

    train_path = output_path.replace(".csv", "_train.csv")
    val_path = output_path.replace(".csv", "_val.csv")
    test_path = output_path.replace(".csv", "_test.csv")

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)

    # Also save the full processed dataset
    df.to_csv(output_path, index=False)

    logger.info("Saved processed data:")
    logger.info("  Full:       %s", output_path)
    logger.info("  Train:      %s", train_path)
    logger.info("  Validation: %s", val_path)
    logger.info("  Test:       %s", test_path)

    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETE")
    print("=" * 60)
    print(f"  Total samples : {len(df)}")
    print(f"  Features      : {len(feature_cols)}")
    print(f"  Target        : {target_col}")
    print(f"  Train split   : {len(X_train)}")
    print(f"  Val split     : {len(X_val)}")
    print(f"  Test split    : {len(X_test)}")
    print("=" * 60)


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess hospital dataset.")
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to raw CSV file.",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Path for output processed CSV.",
    )
    args = parser.parse_args()
    preprocess(args.input, args.output)
