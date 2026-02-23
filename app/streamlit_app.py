"""
app/streamlit_app.py – Sri Lanka Hospital Price Predictor (Enhanced UX)

Improvements:
  1. Live prediction  – predicts instantly as inputs change (no button)
  2. Cost breakdown pie chart  – shows Medication/Room/Lab/Doctor share
  3. Hospital comparison chart – all 5 hospitals side-by-side
  4. Room type comparison chart – all 4 room types side-by-side
"""

import os
import sys
import json
import warnings

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
import joblib

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils import (
    MODEL_FILE, ENCODERS_FILE, SCALER_FILE,
    FEATURE_COLUMNS_FILE, COLUMN_INFO_FILE,
    METRICS_JSON, PLOTS_DIR, DATASET_DIR,
)

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Page Config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="🏥 Hospital Price Predictor – Sri Lanka",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.main-title {
    font-size: 2.3rem; font-weight: 800; color: #1a237e;
    text-align: center; margin-bottom: 0.15rem;
}
.sub-title {
    font-size: 1rem; color: #607d8b;
    text-align: center; margin-bottom: 1.5rem;
}
.prediction-box {
    background: linear-gradient(135deg, #43e97b 0%, #38f9d7 100%);
    border-radius: 18px; padding: 1.8rem 2rem;
    text-align: center; color: #1b5e20;
    box-shadow: 0 8px 25px rgba(67,233,123,0.3);
    margin: 0.5rem 0 1.2rem 0;
}
.prediction-value { font-size: 2.8rem; font-weight: 800; }
.metric-card {
    background: linear-gradient(135deg, #667eea, #764ba2);
    border-radius: 14px; padding: 1.2rem;
    color: white; text-align: center;
    box-shadow: 0 4px 14px rgba(0,0,0,0.12);
}
.metric-value { font-size: 1.8rem; font-weight: 700; }
.metric-label { font-size: 0.82rem; opacity: 0.9; margin-top: 0.2rem; }
.section-header {
    font-size: 0.95rem; font-weight: 700;
    color: #283593; margin-top: 0.9rem; margin-bottom: 0.2rem;
}
.live-badge {
    background: #e8f5e9; color: #2e7d32; border-radius: 20px;
    padding: 3px 12px; font-size: 0.75rem; font-weight: 700;
    display: inline-block; margin-bottom: 8px;
}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached loaders with file-mtime cache busting
# ---------------------------------------------------------------------------
def _model_mtime() -> float:
    files = [MODEL_FILE, ENCODERS_FILE, SCALER_FILE, FEATURE_COLUMNS_FILE, COLUMN_INFO_FILE]
    times = [os.path.getmtime(f) for f in files if os.path.exists(f)]
    return max(times) if times else 0.0


def _dataset_mtime() -> float:
    csv_files = [
        os.path.join(DATASET_DIR, f)
        for f in os.listdir(DATASET_DIR)
        if f.endswith(".csv") and "BACKUP" not in f
    ]
    times = [os.path.getmtime(f) for f in csv_files if os.path.exists(f)]
    return max(times) if times else 0.0


@st.cache_resource
def load_artifacts(_mtime: float = 0.0):
    try:
        model        = joblib.load(MODEL_FILE)
        encoders     = joblib.load(ENCODERS_FILE)
        scaler       = joblib.load(SCALER_FILE)
        feature_cols = joblib.load(FEATURE_COLUMNS_FILE)
        column_info  = joblib.load(COLUMN_INFO_FILE)
        return model, encoders, scaler, feature_cols, column_info
    except FileNotFoundError as e:
        st.error(f"❌ Artifacts not found: {e}")
        st.stop()


@st.cache_data
def load_raw_dataset(_mtime: float = 0.0):
    csv_files = [
        f for f in os.listdir(DATASET_DIR)
        if f.endswith(".csv") and "BACKUP" not in f
    ]
    if not csv_files:
        return None
    df = pd.read_csv(os.path.join(DATASET_DIR, csv_files[0]))
    df["Insurance_Provider"] = df["Insurance_Provider"].fillna("None")
    return df


def load_metrics():
    try:
        with open(METRICS_JSON) as f:
            return json.load(f)
    except FileNotFoundError:
        return None


# ---------------------------------------------------------------------------
# Cost auto-estimation from dataset averages
# ---------------------------------------------------------------------------
COST_COLS = ["Medication_Cost_LKR", "Room_Charges_LKR", "Lab_Charges_LKR", "Doctor_Fee_LKR"]
STAY_COL  = "Length_of_Stay_Days"


def estimate_costs(raw_df: pd.DataFrame, filters: dict) -> dict:
    """Average cost columns for rows matching the selected Hospital / Room / Treatment / Dept."""
    subset = raw_df.copy()
    for col, val in filters.items():
        if col in subset.columns and val is not None:
            subset = subset[subset[col] == val]
            if len(subset) < 10:
                break
    estimates = {}
    for col in COST_COLS + [STAY_COL]:
        estimates[col] = round(
            subset[col].mean() if col in subset.columns else raw_df[col].mean(), 2
        )
    return estimates


# ---------------------------------------------------------------------------
# Prediction helper
# ---------------------------------------------------------------------------
def make_prediction(
    user_row: dict,
    feature_cols: list,
    encoders: dict,
    scaler,
    model,
) -> float:
    """Encode, scale and predict a single row. Returns predicted bill (LKR)."""
    df = pd.DataFrame([user_row])

    # Fill missing feature columns
    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0

    df = df[feature_cols]

    # Encode categoricals
    for col in df.columns:
        if col in encoders:
            le = encoders[col]
            val = str(df[col].values[0])
            df[col] = le.transform([val])[0] if val in le.classes_ else 0

    df = df.astype(float)
    df[df.columns.tolist()] = scaler.transform(df)
    return float(model.predict(df)[0])


# ---------------------------------------------------------------------------
# Chart helpers
# ---------------------------------------------------------------------------
def plot_cost_pie(estimates: dict, prediction: float) -> plt.Figure:
    """Pie chart: cost component breakdown."""
    labels = ["Medication", "Room Charges", "Lab Tests", "Doctor Fee"]
    values = [
        estimates["Medication_Cost_LKR"],
        estimates["Room_Charges_LKR"],
        estimates["Lab_Charges_LKR"],
        estimates["Doctor_Fee_LKR"],
    ]
    colors = ["#667eea", "#43e97b", "#f093fb", "#f5576c"]
    fig, ax = plt.subplots(figsize=(6, 5))
    wedges, texts, autotexts = ax.pie(
        values, labels=labels, autopct="%1.1f%%",
        colors=colors, startangle=140,
        wedgeprops={"edgecolor": "white", "linewidth": 2},
    )
    for t in autotexts:
        t.set_fontsize(11)
        t.set_fontweight("bold")
    ax.set_title("Estimated Cost Breakdown by Category", fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()
    return fig


def plot_hospital_comparison(
    raw_df: pd.DataFrame, base_row: dict,
    feature_cols: list, encoders: dict, scaler, model,
    column_info: dict, current_hospital: str,
) -> plt.Figure:
    """Bar chart: predicted bill for each hospital (same other inputs)."""
    hospitals = column_info.get("Hospital_Name", [])
    bills = []
    for hosp in hospitals:
        row = base_row.copy()
        row["Hospital_Name"] = hosp
        # Update District/Province to match this hospital
        sub = raw_df[raw_df["Hospital_Name"] == hosp]
        if not sub.empty:
            row["District"] = sub["District"].mode()[0]
            row["Province"] = sub["Province"].mode()[0]
        # Re-estimate costs for this hospital
        est = estimate_costs(raw_df, {"Hospital_Name": hosp, "Room_Type": row.get("Room_Type")})
        for c in COST_COLS + [STAY_COL]:
            row[c] = est[c]
        bills.append(make_prediction(row, feature_cols, encoders, scaler, model))

    colors = ["#FF7043" if h == current_hospital else "#667eea" for h in hospitals]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(hospitals, bills, color=colors, edgecolor="white", linewidth=1.5)
    ax.set_ylabel("Estimated Hospital Bill (LKR)", fontsize=11)
    ax.set_title("Predicted Hospital Bill – All Hospitals Compared\n(same patient & treatment)", fontsize=12, fontweight="bold")
    ax.tick_params(axis="x", labelsize=9, rotation=15)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"Rs {x:,.0f}"))

    for bar, val in zip(bars, bills):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(bills) * 0.01,
            f"Rs {val:,.0f}", ha="center", va="bottom", fontsize=8, fontweight="bold"
        )

    ax.legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, color="#FF7043", label="Your selection"),
            plt.Rectangle((0, 0), 1, 1, color="#667eea", label="Other hospitals"),
        ],
        fontsize=9,
    )
    plt.tight_layout()
    return fig


def plot_roomtype_comparison(
    raw_df: pd.DataFrame, base_row: dict,
    feature_cols: list, encoders: dict, scaler, model,
    column_info: dict, current_room: str,
) -> plt.Figure:
    """Bar chart: predicted bill for each room type."""
    room_types = column_info.get("Room_Type", ["General Ward", "ICU", "Private", "Semi-Private"])
    bills = []
    for rt in room_types:
        row = base_row.copy()
        row["Room_Type"] = rt
        est = estimate_costs(raw_df, {"Hospital_Name": row.get("Hospital_Name"), "Room_Type": rt})
        for c in COST_COLS + [STAY_COL]:
            row[c] = est[c]
        bills.append(make_prediction(row, feature_cols, encoders, scaler, model))

    colors = ["#FF7043" if rt == current_room else "#43e97b" for rt in room_types]
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(room_types, bills, color=colors, edgecolor="white", linewidth=1.5)
    ax.set_ylabel("Estimated Hospital Bill (LKR)", fontsize=11)
    ax.set_title("Predicted Bill by Room Type\n(same hospital & treatment)", fontsize=12, fontweight="bold")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"Rs {x:,.0f}"))

    for bar, val in zip(bars, bills):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(bills) * 0.01,
            f"Rs {val:,.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold"
        )

    ax.legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, color="#FF7043", label="Your selection"),
            plt.Rectangle((0, 0), 1, 1, color="#43e97b", label="Other room types"),
        ],
        fontsize=9,
    )
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Main App
# ---------------------------------------------------------------------------
def main():
    st.markdown('<div class="main-title">🏥 Sri Lanka Hospital Price Predictor</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Select hospital & patient details — prediction updates live as you choose</div>', unsafe_allow_html=True)

    model, encoders, scaler, feature_cols, column_info = load_artifacts(_mtime=_model_mtime())
    raw_df = load_raw_dataset(_mtime=_dataset_mtime())
    metrics = load_metrics()

    # =====================================================================
    # SIDEBAR – Inputs (Live, no button required)
    # =====================================================================
    with st.sidebar:
        st.markdown("## 🎛️ Patient & Visit Details")
        st.markdown('<span class="live-badge">⚡ LIVE – updates instantly</span>', unsafe_allow_html=True)
        st.markdown("---")

        st.markdown('<div class="section-header">🏥 Hospital</div>', unsafe_allow_html=True)
        hospital_name = st.selectbox("Hospital Name", column_info.get("Hospital_Name", []))
        department    = st.selectbox("Department",    column_info.get("Department", []))
        room_type     = st.selectbox("Room Type",     column_info.get("Room_Type", []))

        st.markdown('<div class="section-header">💊 Treatment</div>', unsafe_allow_html=True)
        treatment_type  = st.selectbox("Treatment Type",    column_info.get("Treatment_Type", []))
        diagnosis       = st.selectbox("Diagnosis",         column_info.get("Diagnosis", []))
        surgery_performed = st.radio("Surgery Performed?",  ["No", "Yes"], horizontal=True)
        lab_tests       = st.slider("🧪 Lab Tests", 0, 5, 2)

        st.markdown('<div class="section-header">👤 Patient</div>', unsafe_allow_html=True)
        patient_age    = st.slider("Patient Age", 1, 89, 35)
        patient_gender = st.radio("Gender", column_info.get("Patient_Gender", ["Male", "Female"]), horizontal=True)

        st.markdown('<div class="section-header">💳 Payment</div>', unsafe_allow_html=True)
        payment_method    = st.selectbox("Payment Method",    column_info.get("Payment_Method", []))
        insurance_provider = st.selectbox("Insurance Provider", column_info.get("Insurance_Provider", []))

        st.markdown("---")
        if st.button("🔄 Reload Model & Data", use_container_width=True):
            st.cache_resource.clear()
            st.cache_data.clear()
            st.rerun()

    # =====================================================================
    # Build row & auto-estimate costs (runs on every input change)
    # =====================================================================
    filters = {
        "Hospital_Name":  hospital_name,
        "Room_Type":      room_type,
        "Treatment_Type": treatment_type,
        "Department":     department,
    }
    estimates = estimate_costs(raw_df, filters) if raw_df is not None else {c: 50000.0 for c in COST_COLS + [STAY_COL]}

    # Derive district/province from hospital selection
    if raw_df is not None:
        sub = raw_df[raw_df["Hospital_Name"] == hospital_name]
        district = sub["District"].mode()[0] if not sub.empty else "Colombo"
        province = sub["Province"].mode()[0] if not sub.empty else "Western"
    else:
        district, province = "Colombo", "Western"

    base_row = {
        "Hospital_Name":        hospital_name,
        "District":             district,
        "Province":             province,
        "Department":           department,
        "Patient_Gender":       patient_gender,
        "Patient_Age":          patient_age,
        "Diagnosis":            diagnosis,
        "Treatment_Type":       treatment_type,
        "Doctor_Specialty":     department,
        "Room_Type":            room_type,
        "Lab_Tests_Conducted":  lab_tests,
        "Surgery_Performed":    surgery_performed,
        "Medication_Cost_LKR":  estimates["Medication_Cost_LKR"],
        "Room_Charges_LKR":     estimates["Room_Charges_LKR"],
        "Lab_Charges_LKR":      estimates["Lab_Charges_LKR"],
        "Doctor_Fee_LKR":       estimates["Doctor_Fee_LKR"],
        "Insurance_Provider":   insurance_provider,
        "Payment_Method":       payment_method,
        "Length_of_Stay_Days":  estimates[STAY_COL],
        "Year": 2025, "Month": 6,
        "Admission_DayOfWeek": 0, "Admission_Month": 6,
    }

    # ---- LIVE PREDICTION ----
    prediction = make_prediction(base_row, feature_cols, encoders, scaler, model)

    # =====================================================================
    # MAIN AREA – Live Prediction Display
    # =====================================================================
    st.markdown(f"""
    <div class="prediction-box">
        <div style="font-size:1.1rem; margin-bottom:0.3rem;">💰 Estimated Hospital Bill</div>
        <div class="prediction-value">Rs {prediction:,.2f}</div>
        <div style="font-size:0.88rem; margin-top:0.3rem; opacity:0.8;">
            Sri Lankan Rupees &nbsp;•&nbsp; Updates live as you change inputs
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Summary cards row
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🏥 Hospital", hospital_name.split()[0])
    c2.metric("🛏️ Room", room_type)
    c3.metric("💊 Treatment", treatment_type.split()[0])
    c4.metric("🏥 Est. Stay", f"{estimates[STAY_COL]:.1f} days")

    st.markdown("---")

    # =====================================================================
    # TABS
    # =====================================================================
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Cost Breakdown",
        "🏥 Hospital Comparison",
        "🛏️ Room Type Comparison",
        "🧠 Explanations & Metrics",
    ])

    # ------------------------------------------------------------------
    # TAB 1: Cost Breakdown Pie Chart
    # ------------------------------------------------------------------
    with tab1:
        st.markdown("### 💰 Where Does the Money Go?")
        st.caption("Breakdown of the estimated hospital bill by cost category, based on your selections.")

        col_pie, col_info = st.columns([1.2, 1])

        with col_pie:
            fig_pie = plot_cost_pie(estimates, prediction)
            st.pyplot(fig_pie, use_container_width=True)
            plt.close(fig_pie)

        with col_info:
            st.markdown("**Estimated Cost Components:**")
            total_cost = sum(estimates[c] for c in COST_COLS)
            for label, col in zip(
                ["💊 Medication", "🛏️ Room Charges", "🧪 Lab Tests", "👨‍⚕️ Doctor Fee"],
                COST_COLS,
            ):
                pct = estimates[col] / total_cost * 100 if total_cost > 0 else 0
                st.metric(label, f"Rs {estimates[col]:,.0f}", f"{pct:.1f}% of total")

            st.markdown("---")
            st.info("""
            **📖 Note:** These cost values are automatically estimated from 
            historical averages of patients with the same Hospital, 
            Room Type, and Treatment Type.
            """)

        # Auto-estimated breakdown (collapsible)
        with st.expander("🔍 Full auto-estimated values used in prediction"):
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Medication", f"Rs {estimates['Medication_Cost_LKR']:,.0f}")
            c2.metric("Room",       f"Rs {estimates['Room_Charges_LKR']:,.0f}")
            c3.metric("Lab",        f"Rs {estimates['Lab_Charges_LKR']:,.0f}")
            c4.metric("Doctor Fee", f"Rs {estimates['Doctor_Fee_LKR']:,.0f}")
            c5.metric("Stay",       f"{estimates[STAY_COL]:.1f} days")

    # ------------------------------------------------------------------
    # TAB 2: Hospital Comparison
    # ------------------------------------------------------------------
    with tab2:
        st.markdown("### 🏥 Which Hospital is Cheapest for This Treatment?")
        st.caption("Predicted bill across all hospitals using the same patient details, diagnosis and room type.")

        fig_hosp = plot_hospital_comparison(
            raw_df, base_row, feature_cols, encoders, scaler, model,
            column_info, hospital_name,
        )
        st.pyplot(fig_hosp, use_container_width=True)
        plt.close(fig_hosp)

        st.info("""
        **📖 How to use this chart:**
        - 🔴 Orange bar = your currently selected hospital
        - 🔵 Blue bars = other hospitals with the same treatment & room type
        - Pick the hospital with the lowest bar to minimise cost
        """)

    # ------------------------------------------------------------------
    # TAB 3: Room Type Comparison
    # ------------------------------------------------------------------
    with tab3:
        st.markdown("### 🛏️ How Much Does Room Type Affect the Bill?")
        st.caption("Predicted bill for each room type at the same hospital with the same treatment.")

        fig_room = plot_roomtype_comparison(
            raw_df, base_row, feature_cols, encoders, scaler, model,
            column_info, room_type,
        )
        st.pyplot(fig_room, use_container_width=True)
        plt.close(fig_room)

        st.info("""
        **📖 How to use this chart:**
        - 🔴 Orange bar = your currently selected room type
        - 🟢 Green bars = other room types at the same hospital
        - Choosing **General Ward** typically gives the lowest bill
        """)

    # ------------------------------------------------------------------
    # TAB 4: Explanations & Metrics
    # ------------------------------------------------------------------
    with tab4:
        sub1, sub2 = st.tabs(["🧠 SHAP Explanations", "📊 Model Metrics"])

        with sub1:
            st.markdown("### Why This Price? (Local SHAP Explanation)")
            st.caption("Shows which factors pushed the predicted bill up or down specifically for your inputs.")

            try:
                input_df = pd.DataFrame([base_row])
                for col in feature_cols:
                    if col not in input_df.columns:
                        input_df[col] = 0
                input_df = input_df[feature_cols]
                for col in input_df.columns:
                    if col in encoders:
                        le = encoders[col]
                        val = str(input_df[col].values[0])
                        input_df[col] = le.transform([val])[0] if val in le.classes_ else 0
                input_df = input_df.astype(float)
                input_df[input_df.columns.tolist()] = scaler.transform(input_df)

                explainer = shap.TreeExplainer(model)
                shap_vals = explainer.shap_values(input_df)
                explanation = shap.Explanation(
                    values=shap_vals[0],
                    base_values=float(explainer.expected_value),
                    data=input_df.values[0],
                    feature_names=feature_cols,
                )
                fig_w, ax_w = plt.subplots(figsize=(10, 6))
                shap.plots.waterfall(explanation, show=False, max_display=12)
                plt.title("SHAP Waterfall – Factors Driving This Price Estimate", fontsize=13, fontweight="bold")
                plt.tight_layout()
                local_path = os.path.join(PLOTS_DIR, "shap_local_waterfall.png")
                fig_w.savefig(local_path, dpi=150, bbox_inches="tight")
                plt.close(fig_w)
                st.image(local_path, use_container_width=True)
            except Exception as e:
                st.warning(f"Could not generate SHAP plot: {e}")

            st.info("""
            **📖 Reading this chart:**
            - **Red bars** push the bill **higher**
            - **Blue bars** push the bill **lower**
            - E[f(x)] = average bill across all patients
            - f(x) = your specific predicted bill
            """)

            st.markdown("---")
            st.markdown("### 🌍 Global Feature Importance")
            shap_sum = os.path.join(PLOTS_DIR, "shap_summary.png")
            feat_imp = os.path.join(PLOTS_DIR, "feature_importance.png")
            gc1, gc2 = st.columns(2)
            with gc1:
                if os.path.exists(shap_sum):
                    st.image(shap_sum, caption="SHAP Summary – Impact Across All Patients", use_container_width=True)
            with gc2:
                if os.path.exists(feat_imp):
                    st.image(feat_imp, caption="Feature Importance (Avg SHAP)", use_container_width=True)

        with sub2:
            st.markdown("### 📊 Model Evaluation on Test Data")
            if metrics:
                mc1, mc2, mc3 = st.columns(3)
                with mc1:
                    st.markdown(f"""<div class="metric-card">
                        <div class="metric-label">Root Mean Squared Error</div>
                        <div class="metric-value">Rs {metrics['RMSE']:,.0f}</div>
                        <div class="metric-label">↓ Lower is better</div>
                    </div>""", unsafe_allow_html=True)
                with mc2:
                    st.markdown(f"""<div class="metric-card" style="background:linear-gradient(135deg,#f093fb,#f5576c)">
                        <div class="metric-label">Mean Absolute Error</div>
                        <div class="metric-value">Rs {metrics['MAE']:,.0f}</div>
                        <div class="metric-label">↓ Lower is better</div>
                    </div>""", unsafe_allow_html=True)
                with mc3:
                    st.markdown(f"""<div class="metric-card" style="background:linear-gradient(135deg,#4facfe,#00f2fe)">
                        <div class="metric-label">R² Score</div>
                        <div class="metric-value">{metrics['R2_Score']:.4f}</div>
                        <div class="metric-label">↑ Closer to 1.0 = perfect</div>
                    </div>""", unsafe_allow_html=True)

                st.markdown("---")
                pva = os.path.join(PLOTS_DIR, "predicted_vs_actual.png")
                res = os.path.join(PLOTS_DIR, "residual_histogram.png")
                pa, pb = st.columns(2)
                with pa:
                    if os.path.exists(pva):
                        st.image(pva, caption="Predicted vs Actual Bill", use_container_width=True)
                with pb:
                    if os.path.exists(res):
                        st.image(res, caption="Prediction Error Distribution", use_container_width=True)
            else:
                st.warning("Run `python src/evaluate.py` first.")

    st.markdown("---")
    st.markdown(
        "<div style='text-align:center;color:#9e9e9e;font-size:0.8rem;'>"
        "Sri Lanka Hospital Price Predictor • XGBoost + SHAP • Streamlit</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
