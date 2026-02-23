"""
src/utils.py – Shared utilities and constants for the ML pipeline.
"""

import os
import re
import logging

# ---------------------------------------------------------------------------
# Project Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
PLOTS_DIR = os.path.join(OUTPUTS_DIR, "plots")
DATASET_DIR = os.path.join(PROJECT_ROOT, "dataset")

# Ensure directories exist
for d in [MODELS_DIR, OUTPUTS_DIR, PLOTS_DIR]:
    os.makedirs(d, exist_ok=True)

# ---------------------------------------------------------------------------
# File Names
# ---------------------------------------------------------------------------
MODEL_FILE = os.path.join(MODELS_DIR, "xgb_model.joblib")
ENCODERS_FILE = os.path.join(MODELS_DIR, "label_encoders.joblib")
SCALER_FILE = os.path.join(MODELS_DIR, "scaler.joblib")
FEATURE_COLUMNS_FILE = os.path.join(MODELS_DIR, "feature_columns.joblib")
COLUMN_INFO_FILE = os.path.join(MODELS_DIR, "column_info.joblib")
METRICS_JSON = os.path.join(OUTPUTS_DIR, "metrics.json")
METRICS_CSV = os.path.join(OUTPUTS_DIR, "metrics_table.csv")

# ---------------------------------------------------------------------------
# Target Column Detection
# ---------------------------------------------------------------------------
# Priority list of candidate target column patterns
TARGET_CANDIDATES = [
    "total_bill_lkr",
    "total_bill",
    "price",
    "bill",
    "cost",
    "amount",
    "charge",
]


def detect_target_column(columns: list) -> str:
    """
    Auto-detect the target column.
    Returns the matched column name, or raises ValueError if none found.
    """
    lower_cols = {c.lower(): c for c in columns}

    # Exact match first
    for candidate in TARGET_CANDIDATES:
        if candidate in lower_cols:
            col = lower_cols[candidate]
            print(f"[INFO] Target column detected: '{col}'")
            logging.info("Target column detected: '%s'", col)
            return col

    # Partial match
    for candidate in TARGET_CANDIDATES:
        for lc, orig in lower_cols.items():
            if candidate in lc:
                print(f"[INFO] Target column detected (partial match): '{orig}'")
                logging.info("Target column detected (partial match): '%s'", orig)
                return orig

    raise ValueError(
        f"Could not auto-detect target column. "
        f"Columns available: {columns}. "
        f"Please rename your target column to one of: {TARGET_CANDIDATES}"
    )


# ---------------------------------------------------------------------------
# Currency Cleaning
# ---------------------------------------------------------------------------
def clean_currency_value(value) -> float:
    """
    Clean a single currency value.
    Handles formats like:
      - 'Rs 1,200.50'  → 1200.50
      - 'Rs 12 Lakh'   → 1_200_000.0
      - 'Rs 1.5 Mn'    → 1_500_000.0
      - Already numeric → returned as-is
    """
    # Already numeric
    if isinstance(value, (int, float)):
        return float(value)

    if not isinstance(value, str):
        return float("nan")

    text = value.strip()

    # Remove 'Rs', 'LKR' prefixes (case-insensitive)
    text = re.sub(r"(?i)^(rs\.?|lkr)\s*", "", text)

    # Handle 'Lakh' multiplier (1 Lakh = 100,000)
    lakh_match = re.search(r"(?i)([\d,\.]+)\s*lakh", text)
    if lakh_match:
        num = float(lakh_match.group(1).replace(",", ""))
        return num * 100_000

    # Handle 'Mn' / 'Million' multiplier
    mn_match = re.search(r"(?i)([\d,\.]+)\s*(mn|million)", text)
    if mn_match:
        num = float(mn_match.group(1).replace(",", ""))
        return num * 1_000_000

    # Remove commas and try to convert
    text = text.replace(",", "")
    try:
        return float(text)
    except ValueError:
        return float("nan")


def clean_currency_column(series):
    """Apply currency cleaning to an entire pandas Series."""
    return series.apply(clean_currency_value)


# ---------------------------------------------------------------------------
# Logging Setup
# ---------------------------------------------------------------------------
def setup_logging(name: str = "ml_pipeline") -> logging.Logger:
    """Configure and return a logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler()
        handler.setLevel(logging.INFO)
        fmt = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger
