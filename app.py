import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st

from preprocess import (
    FURNISHING_MAP,
    TRANSACTION_MAP,
    format_inr,
    inputs_to_frame,
    load_artifacts,
)

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "house_price_model.pkl"
METRICS_PATH = PROJECT_ROOT / "model_metrics.json"
DATASET_PATH = PROJECT_ROOT / "house_prices.csv.gz"

st.set_page_config(
    page_title="House Price AI | Property Valuation",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    color: var(--text-color);
}

.block-container {
    padding-top: 1.5rem;
    max-width: 1200px;
}

.hero {
    background: linear-gradient(145deg, #0c1222 0%, #162544 45%, #1e40af 100%);
    border-radius: 24px;
    padding: 2.75rem 3rem;
    margin-bottom: 1.5rem;
    color: #f8fafc;
    box-shadow: 0 32px 64px rgba(12, 18, 34, 0.22);
    position: relative;
    overflow: hidden;
}

.hero::after {
    content: "";
    position: absolute;
    top: -40%;
    right: -8%;
    width: 340px;
    height: 340px;
    background: radial-gradient(circle, rgba(96, 165, 250, 0.25) 0%, transparent 70%);
    pointer-events: none;
}

.hero-badge {
    display: inline-block;
    background: rgba(34, 197, 94, 0.18);
    border: 1px solid rgba(74, 222, 128, 0.45);
    color: #bbf7d0;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    padding: 0.35rem 0.85rem;
    border-radius: 999px;
    margin-bottom: 1rem;
}

.hero-title {
    font-family: 'Playfair Display', serif;
    font-size: 2.75rem;
    line-height: 1.12;
    margin: 0 0 0.85rem 0;
    font-weight: 700;
}

.hero-subtitle {
    font-size: 1.05rem;
    color: rgba(248, 250, 252, 0.82);
    max-width: 640px;
    margin: 0 0 1.75rem 0;
    line-height: 1.6;
}

.metric-strip {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 1rem;
}

.metric-card {
    background: rgba(255, 255, 255, 0.08);
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 16px;
    padding: 1rem 1.15rem;
    backdrop-filter: blur(8px);
}

.metric-card.accent {
    background: rgba(34, 197, 94, 0.12);
    border-color: rgba(74, 222, 128, 0.35);
}

.metric-label {
    color: rgba(248, 250, 252, 0.72);
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-bottom: 0.35rem;
}

.metric-value {
    color: #ffffff;
    font-size: 1.65rem;
    font-weight: 700;
    line-height: 1.2;
}

.metric-value.green {
    color: #86efac;
}

.accuracy-bar-wrap {
    margin-top: 0.5rem;
    background: rgba(255, 255, 255, 0.12);
    border-radius: 999px;
    height: 6px;
    overflow: hidden;
}

.accuracy-bar-fill {
    height: 100%;
    background: linear-gradient(90deg, #22c55e, #86efac);
    border-radius: 999px;
}

.panel {
    background: var(--background-color);
    border: 1px solid var(--secondary-background-color);
    border-radius: 18px;
    padding: 1.5rem 1.75rem;
    box-shadow: 0 4px 20px rgba(15, 23, 42, 0.04);
    margin-bottom: 1rem;
}

.panel-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: var(--text-color);
    margin: 0 0 0.35rem 0;
}

.panel-caption {
    color: var(--text-color);
    opacity: 0.7;
    font-size: 0.88rem;
    margin: 0 0 1.25rem 0;
}

.result-hero {
    background: linear-gradient(135deg, rgba(37, 99, 235, 0.08) 0%, rgba(34, 197, 94, 0.08) 100%);
    border: 1px solid var(--secondary-background-color);
    border-radius: 20px;
    padding: 2rem 2.25rem;
    text-align: center;
    margin: 1rem 0 1.5rem 0;
}

.result-price {
    font-family: 'Playfair Display', serif;
    font-size: 3rem;
    font-weight: 700;
    color: var(--text-color);
    margin: 0;
    line-height: 1.1;
}

.result-range {
    color: var(--text-color);
    opacity: 0.85;
    font-size: 0.95rem;
    margin-top: 0.65rem;
}

.accuracy-pill {
    display: inline-block;
    background: #dcfce7;
    color: #166534;
    font-weight: 600;
    font-size: 0.82rem;
    padding: 0.35rem 0.9rem;
    border-radius: 999px;
    margin-top: 1rem;
    border: 1px solid #bbf7d0;
}

.sidebar-header {
    font-family: 'Playfair Display', serif;
    font-size: 1.35rem;
    font-weight: 700;
    color: #f8fafc !important;
    margin-bottom: 0.4rem;
    letter-spacing: -0.01em;
}

.sidebar-caption {
    color: #94a3b8 !important;
    font-size: 0.82rem;
    margin-bottom: 1.75rem;
    line-height: 1.4;
}

.sidebar-card {
    background: rgba(30, 41, 59, 0.4) !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    border-radius: 14px;
    padding: 1.1rem 1.2rem;
    margin-top: 1.25rem;
    font-size: 0.85rem;
    line-height: 1.6;
    color: #94a3b8 !important;
}

.sidebar-card strong {
    color: #f8fafc !important;
}

div.stButton > button[kind="primary"],
div.stButton > button {
    background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%);
    color: white;
    border: none;
    border-radius: 12px;
    font-weight: 600;
    padding: 0.75rem 1.5rem;
    box-shadow: 0 8px 20px rgba(37, 99, 235, 0.28);
    transition: all 0.2s ease;
}

div.stButton > button:hover {
    border: none;
    color: white;
    box-shadow: 0 12px 28px rgba(37, 99, 235, 0.38);
    transform: translateY(-1px);
}

.footer {
    text-align: center;
    color: #94a3b8;
    font-size: 0.82rem;
    padding: 1.5rem 0 0.5rem 0;
    border-top: 1px solid #e2e8f0;
    margin-top: 2rem;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0b0f19 0%, #0f172a 100%) !important;
    border-right: 1px solid rgba(255, 255, 255, 0.06) !important;
}

/* Premium Sidebar Labels Style */
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] label p,
[data-testid="stSidebar"] label[data-testid="stWidgetLabel"] p {
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    color: #94a3b8 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.06em !important;
    margin-bottom: 0.25rem !important;
}

/* Premium Sidebar Input Boxes & Select Boxes */
[data-testid="stSidebar"] div[data-baseweb="input"] {
    background-color: #1e293b !important;
    border: 1px solid #334155 !important;
    border-radius: 10px !important;
    transition: all 0.2s ease-in-out !important;
}

[data-testid="stSidebar"] div[data-baseweb="select"] > div {
    background-color: #1e293b !important;
    border: 1px solid #334155 !important;
    border-radius: 10px !important;
    transition: all 0.2s ease-in-out !important;
}

/* Input Fields text color */
[data-testid="stSidebar"] input {
    color: #f8fafc !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 500 !important;
}

/* Dropdowns selected text */
[data-testid="stSidebar"] div[role="combobox"] span,
[data-testid="stSidebar"] div[role="combobox"] div {
    color: #f8fafc !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 500 !important;
}

/* Hover States */
[data-testid="stSidebar"] div[data-baseweb="input"]:hover,
[data-testid="stSidebar"] div[data-baseweb="select"] > div:hover {
    border-color: #475569 !important;
    background-color: #243046 !important;
}

/* Focus States */
[data-testid="stSidebar"] div[data-baseweb="input"]:focus-within,
[data-testid="stSidebar"] div[data-baseweb="select"] > div:focus-within {
    border-color: #3b82f6 !important;
    background-color: #1e293b !important;
    box-shadow: 0 0 0 1px #3b82f6 !important;
}

/* Number input step buttons */
[data-testid="stSidebar"] div[data-testid="stNumberInput"] button {
    background-color: transparent !important;
    border: none !important;
    color: #94a3b8 !important;
    transition: color 0.15s ease !important;
}

[data-testid="stSidebar"] div[data-testid="stNumberInput"] button:hover {
    color: #3b82f6 !important;
}

@media (max-width: 768px) {
    .metric-strip {
        grid-template-columns: repeat(2, 1fr);
    }
    .hero-title {
        font-size: 2rem;
    }
    .result-price {
        font-size: 2.25rem;
    }
}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics():
    if METRICS_PATH.exists():
        with METRICS_PATH.open(encoding="utf-8") as f:
            return json.load(f)
    return None


@st.cache_data
def load_dataset():
    return pd.read_csv(DATASET_PATH)


artifacts = load_artifacts()
top_locations = artifacts["top_locations"] if artifacts else ["new-delhi", "bangalore", "mumbai"]
location_options = top_locations + ["Other"]
furnishing_options = artifacts["furnishing_options"] if artifacts else list(FURNISHING_MAP.keys())
transaction_options = artifacts["transaction_options"] if artifacts else ["Resale", "New Property", "Other"]
feature_medians = artifacts["feature_medians"] if artifacts else {}


model_loaded = False
model = None
try:
    model = load_model()
    model_loaded = True
except Exception as exc:
    st.error(f"Could not load the trained model: {exc}")

metrics = load_metrics() if model_loaded else None

if "predicted" not in st.session_state:
    st.session_state.predicted = False
if "prediction_value" not in st.session_state:
    st.session_state.prediction_value = 0.0
if "input_data" not in st.session_state:
    st.session_state.input_data = None
if "last_inputs" not in st.session_state:
    st.session_state.last_inputs = {}

r2 = metrics["r2_score"] if metrics else 0.0
accuracy_pct = f"{r2 * 100:.1f}%"
accuracy_bar_width = int(r2 * 100)
rmse_text = format_inr(metrics["rmse"]) if metrics else "N/A"
mae_text = format_inr(metrics["mae"]) if metrics else "N/A"
mae_value = metrics["mae"] if metrics else 0.0
samples_text = f"{metrics['validation_samples']:,}" if metrics else "N/A"

st.markdown(
    f"""
<div class="hero">
    <div class="hero-badge">{"Model Ready" if model_loaded else "Model Unavailable"}</div>
    <div class="hero-title">House Price Intelligence</div>
    <p class="hero-subtitle">
        AI-powered property valuation with explainable insights.
        Trained on Indian property listings from <strong>house_prices.csv</strong>
        with <strong>{accuracy_pct} accuracy (R²)</strong> on held-out validation homes.
    </p>
    <div class="metric-strip">
        <div class="metric-card accent">
            <div class="metric-label">Model Accuracy (R²)</div>
            <div class="metric-value green">{accuracy_pct}</div>
            <div class="accuracy-bar-wrap">
                <div class="accuracy-bar-fill" style="width: {accuracy_bar_width}%;"></div>
            </div>
        </div>
        <div class="metric-card">
            <div class="metric-label">Validation RMSE</div>
            <div class="metric-value">{rmse_text}</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">Validation MAE</div>
            <div class="metric-value">{mae_text}</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">Validation Samples</div>
            <div class="metric-value">{samples_text}</div>
        </div>
    </div>
</div>
""",
    unsafe_allow_html=True,
)

st.sidebar.markdown('<p class="sidebar-header">Property Details</p>', unsafe_allow_html=True)
st.sidebar.markdown('<p class="sidebar-caption">Adjust the inputs below to estimate market value in INR.</p>', unsafe_allow_html=True)

area_sqft = st.sidebar.number_input(
    "Carpet / Super Area (sq ft)",
    min_value=200,
    max_value=5000,
    value=int(feature_medians.get("AreaSqFt", 900)),
    step=25,
)
bhk = st.sidebar.number_input("BHK", min_value=1, max_value=10, value=int(feature_medians.get("BHK", 2)), step=1)
bathrooms = st.sidebar.number_input(
    "Bathrooms",
    min_value=1,
    max_value=10,
    value=int(feature_medians.get("Bathroom", 2)),
    step=1,
)
balconies = st.sidebar.number_input(
    "Balconies",
    min_value=0,
    max_value=10,
    value=int(feature_medians.get("Balcony", 2)),
    step=1,
)
floor_number = st.sidebar.number_input(
    "Floor Number",
    min_value=0,
    max_value=50,
    value=int(feature_medians.get("FloorNumber", 3)),
    step=1,
    help="Use 0 for ground floor.",
)
total_floors = st.sidebar.number_input(
    "Total Floors in Building",
    min_value=1,
    max_value=60,
    value=int(feature_medians.get("TotalFloors", 12)),
    step=1,
)
parking_slots = st.sidebar.number_input(
    "Car Parking Slots",
    min_value=0,
    max_value=5,
    value=int(feature_medians.get("ParkingSlots", 1)),
    step=1,
)
furnishing = st.sidebar.selectbox("Furnishing", furnishing_options, index=0)
transaction = st.sidebar.selectbox("Transaction Type", transaction_options, index=0)
location = st.sidebar.selectbox("City / Location", location_options, index=0)

location_code = top_locations.index(location) + 1 if location in top_locations else 0

st.sidebar.markdown(
    f"""
<div class="sidebar-card">
<strong>Model</strong><br>
Random Forest Regressor<br><br>
<strong>Accuracy</strong><br>
R² = {accuracy_pct} · MAE = {mae_text}<br><br>
<strong>Dataset</strong><br>
house_prices.csv (India)<br><br>
<strong>Features</strong><br>
Area · BHK · Baths · Balcony · Floor · Parking · Furnishing · City
</div>
""",
    unsafe_allow_html=True,
)

current_inputs = {
    "area_sqft": area_sqft,
    "bhk": bhk,
    "bathrooms": bathrooms,
    "balconies": balconies,
    "floor_number": floor_number,
    "total_floors": total_floors,
    "parking_slots": parking_slots,
    "furnishing": furnishing,
    "transaction": transaction,
    "location": location,
}

if current_inputs != st.session_state.last_inputs:
    st.session_state.predicted = False

tab_predict, tab_insights, tab_data = st.tabs(
    ["Predict Price", "Model Performance", "Dataset Explorer"]
)

with tab_predict:
    left, right = st.columns([1.1, 1])

    with left:
        st.markdown(
            """
<div class="panel">
    <p class="panel-title">Estimate Property Value</p>
    <p class="panel-caption">
        Configure property attributes in the sidebar, then run a prediction.
        Results include estimated price, accuracy context, and SHAP explanations.
    </p>
</div>
""",
            unsafe_allow_html=True,
        )

        predict_clicked = st.button("Run Prediction", type="primary", use_container_width=True)

        if predict_clicked and model_loaded:
            model_inputs = {
                "AreaSqFt": area_sqft,
                "BHK": bhk,
                "Bathroom": bathrooms,
                "Balcony": balconies,
                "FloorNumber": floor_number,
                "TotalFloors": total_floors,
                "ParkingSlots": parking_slots,
                "FurnishingCode": FURNISHING_MAP[furnishing],
                "TransactionCode": TRANSACTION_MAP.get(transaction, 2),
                "LocationCode": location_code,
            }
            input_df = inputs_to_frame(model_inputs, feature_medians)

            prediction = model.predict(input_df)
            st.session_state.prediction_value = float(prediction[0])
            st.session_state.input_data = input_df
            st.session_state.predicted = True
            st.session_state.last_inputs = current_inputs.copy()

        if not st.session_state.predicted:
            st.info("Set property details in the sidebar and click **Run Prediction**.")

    with right:
        if metrics:
            st.markdown("#### Live Model Accuracy")
            st.progress(r2, text=f"R² Score: {accuracy_pct}")
            st.caption(
                f"The model explains **{accuracy_pct}** of price variation on unseen homes. "
                f"Typical error is about **{mae_text}** (MAE)."
            )

            perf_mini = pd.DataFrame(
                {
                    "Metric": ["Accuracy (R²)", "RMSE", "MAE"],
                    "Value": [accuracy_pct, rmse_text, mae_text],
                }
            )
            st.dataframe(perf_mini, hide_index=True, use_container_width=True)

    if st.session_state.predicted:
        price = st.session_state.prediction_value
        low = max(0, price - mae_value)
        high = price + mae_value

        st.markdown(
            f"""
<div class="result-hero">
    <p style="margin:0;color:#64748b;font-size:0.85rem;font-weight:600;letter-spacing:0.06em;text-transform:uppercase;">
        Estimated Market Value
    </p>
    <p class="result-price">{format_inr(price)}</p>
    <p class="result-range">
        Likely range (± MAE): <strong>{format_inr(low)}</strong> – <strong>{format_inr(high)}</strong>
    </p>
    <span class="accuracy-pill">Model accuracy: {accuracy_pct} R² · Error band ± {mae_text}</span>
</div>
""",
            unsafe_allow_html=True,
        )

        detail_cols = st.columns(4)
        detail_cols[0].metric("Area", f"{area_sqft:,} sq ft")
        detail_cols[1].metric("BHK / Baths", f"{bhk} / {bathrooms}")
        detail_cols[2].metric("Floor", f"{floor_number} / {total_floors}")
        detail_cols[3].metric("City", location.replace("-", " ").title())

        st.markdown("---")
        st.markdown("### Feature Influence (SHAP)")
        st.caption("How each input pushes the estimate above or below the model baseline.")

        try:
            explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
            shap_values = explainer.shap_values(st.session_state.input_data)
            base_val = explainer.expected_value
            if hasattr(base_val, "__len__"):
                base_val = base_val[0]

            fig, _ = plt.subplots(figsize=(10, 4))
            shap.plots.waterfall(
                shap.Explanation(
                    values=shap_values[0],
                    base_values=base_val,
                    data=st.session_state.input_data.iloc[0],
                    feature_names=st.session_state.input_data.columns,
                ),
                show=False,
            )
            plt.title("Valuation Drivers", fontsize=12, fontweight="bold", pad=12)
            st.pyplot(fig)
            plt.close(fig)
        except Exception as exc:
            st.warning(f"SHAP explanation unavailable: {exc}")

        report = pd.DataFrame(
            {
                "Area (sq ft)": [area_sqft],
                "BHK": [bhk],
                "Bathrooms": [bathrooms],
                "Balconies": [balconies],
                "Floor Number": [floor_number],
                "Total Floors": [total_floors],
                "Parking Slots": [parking_slots],
                "Furnishing": [furnishing],
                "Transaction": [transaction],
                "City": [location],
                "Estimated Value (INR)": [price],
                "Model Accuracy R2": [r2],
                "Model Accuracy Percent": [accuracy_pct],
                "Typical Error MAE (INR)": [mae_value],
            }
        )
        st.download_button(
            label="Download Report (CSV)",
            data=report.to_csv(index=False),
            file_name="house_price_prediction_report.csv",
            mime="text/csv",
            use_container_width=True,
        )

with tab_insights:
    st.markdown("### Model Performance & Architecture")

    if metrics:
        top_cols = st.columns(4)
        top_cols[0].metric("Accuracy (R²)", accuracy_pct, help="Higher is better — max 100%")
        top_cols[1].metric("RMSE", rmse_text, help="Root mean squared error in INR")
        top_cols[2].metric("MAE", mae_text, help="Average absolute error in INR")
        top_cols[3].metric("Validation Homes", samples_text)

    perf_col1, perf_col2 = st.columns([1.2, 1])

    with perf_col1:
        if metrics:
            st.markdown("#### Accuracy Breakdown")
            st.progress(r2, text=f"Overall model accuracy: {accuracy_pct}")

            perf_df = pd.DataFrame(
                {
                    "Metric": ["R² Score (Accuracy)", "RMSE", "MAE", "Validation Set Size"],
                    "Value": [
                        f"{metrics['r2_score'] * 100:.2f}%",
                        format_inr(metrics["rmse"]),
                        format_inr(metrics["mae"]),
                        f"{metrics['validation_samples']:,} homes",
                    ],
                    "Meaning": [
                        "Share of price variation explained",
                        "Typical large prediction error",
                        "Average INR error per home",
                        "Held-out test split (30%)",
                    ],
                }
            )
            st.dataframe(perf_df, hide_index=True, use_container_width=True)
            st.caption(
                "Metrics computed on a held-out 30% validation split "
                "(same split used during training in main.py)."
            )
        else:
            st.warning("Run `python main.py` to generate model_metrics.json.")

        if model_loaded and hasattr(model, "feature_importances_"):
            st.markdown("#### Feature Importance")
            importance_df = pd.DataFrame(
                {
                    "Feature": model.feature_names_in_,
                    "Importance": model.feature_importances_,
                }
            ).sort_values("Importance", ascending=False)
            st.bar_chart(importance_df.set_index("Feature"))

    with perf_col2:
        st.markdown(
            """
#### How it works

The app uses a **Random Forest Regressor** trained on **house_prices.csv**,
an Indian real estate dataset with 180K+ property listings.

**Accuracy metrics**
- **R² (Accuracy)** — percentage of price variation the model explains
- **RMSE** — typical large prediction error in INR
- **MAE** — average absolute INR error per prediction

Higher R² and lower RMSE/MAE indicate stronger performance on unseen homes.
"""
        )
        if metrics and metrics.get("best_params"):
            st.markdown("#### Best Hyperparameters")
            st.json(metrics["best_params"])

with tab_data:
    st.markdown("### Training Data Overview")
    try:
        from preprocess import TARGET_COLUMN, engineer_features

        raw_data = load_dataset()
        engineered, _ = engineer_features(raw_data, top_locations)
        engineered["ParsedPrice"] = engineered[TARGET_COLUMN]

        chart_col, stats_col = st.columns(2)

        with chart_col:
            st.markdown("#### Property Price Distribution (INR)")
            price_data = engineered["ParsedPrice"].dropna()
            fig, ax = plt.subplots(figsize=(8, 4.5))
            ax.hist(price_data / 1e7, bins=40, color="#2563eb", edgecolor="white", alpha=0.9)
            ax.set_xlabel("Price (Crore INR)")
            ax.set_ylabel("Number of Listings")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(axis="y", linestyle="--", alpha=0.25)
            st.pyplot(fig)
            plt.close(fig)

        with stats_col:
            st.markdown("#### Dataset Summary")
            summary_df = pd.DataFrame(
                {
                    "Metric": [
                        "Average Price",
                        "Median Price",
                        "Minimum Price",
                        "Maximum Price",
                        "Total Records",
                        "Cities Covered",
                    ],
                    "Value": [
                        format_inr(price_data.mean()),
                        format_inr(price_data.median()),
                        format_inr(price_data.min()),
                        format_inr(price_data.max()),
                        f"{len(raw_data):,}",
                        f"{raw_data['location'].nunique():,}",
                    ],
                }
            )
            st.dataframe(summary_df, hide_index=True, use_container_width=True)

        st.markdown("#### Top Cities")
        city_counts = raw_data["location"].value_counts().head(10).reset_index()
        city_counts.columns = ["City", "Listings"]
        st.dataframe(city_counts, hide_index=True, use_container_width=True)

        st.markdown("#### Sample Records")
        display_cols = [
            "Title",
            "location",
            "Carpet Area",
            "Bathroom",
            "Balcony",
            "Furnishing",
            "Amount(in rupees)",
        ]
        st.dataframe(raw_data[display_cols].head(15), use_container_width=True)
    except Exception as exc:
        st.error(f"Could not load training data: {exc}")

st.markdown(
    """
<div class="footer">
House Price AI · Vipin Kumar Singh · Automation & Robotics Engineering · Army Institute of Technology, Pune
</div>
""",
    unsafe_allow_html=True,
)
