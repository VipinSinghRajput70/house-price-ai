import streamlit as st
import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt
import numpy as np

# ---------------------
# Page Config
# ---------------------
st.set_page_config(
    page_title="House Price AI",
    page_icon="🏠",
    layout="wide"
)

# ---------------------
# Load Model
# ---------------------
@st.cache_resource
def load_model():
    return joblib.load("house_price_model.pkl")

model = load_model()

# ---------------------
# Title
# ---------------------
st.title("🏠 AI House Price Prediction")

st.markdown("""
This AI system predicts **house prices** using a trained **Machine Learning model**.  
Enter house details on the left to estimate the price.
""")

# ---------------------
# Sidebar Inputs
# ---------------------
st.sidebar.header("House Details")

gr_liv_area = st.sidebar.number_input("Living Area (sq ft)", 0)

bedrooms = st.sidebar.number_input("Bedrooms", 0)

full_bath = st.sidebar.number_input("Bathrooms", 0)

garage_cars = st.sidebar.number_input("Garage Capacity", 0)

house_age = st.sidebar.number_input("House Age", 0)

# NEW FEATURE
location = st.sidebar.selectbox(
    "Location",
    ["Urban", "Suburban", "Rural"]
)

location_map = {
    "Urban":3,
    "Suburban":2,
    "Rural":1
}

location_value = location_map[location]

st.sidebar.write("Model: Random Forest")

# ---------------------
# Prediction
# ---------------------
if st.button("Predict Price"):

    columns = model.feature_names_in_

    input_data = pd.DataFrame([[0]*len(columns)], columns=columns)

    input_data["GrLivArea"] = gr_liv_area
    input_data["BedroomAbvGr"] = bedrooms
    input_data["FullBath"] = full_bath
    input_data["GarageCars"] = garage_cars

    if "HouseAge" in columns:
        input_data["HouseAge"] = house_age

    if "LocationScore" in columns:
        input_data["LocationScore"] = location_value

    prediction = model.predict(input_data)
    confidence = np.round(model.score(input_data, prediction.reshape(-1,1)) * 100, 2)

    # ---------------------
    # Prediction Metrics
    # ---------------------
    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            label="Predicted House Price",
            value=f"${prediction[0]:,.0f}"
        )

    with col2:
        st.metric(
        label="Prediction Confidence",
        value=f"{confidence}%"
    )

    # ---------------------
    # SHAP Explanation
    # ---------------------
    st.subheader("Why this price was predicted")

    explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")

    shap_values = explainer.shap_values(input_data)

    fig, ax = plt.subplots()

    shap.plots.waterfall(
        shap.Explanation(
            values=shap_values[0],
            base_values=explainer.expected_value,
            data=input_data.iloc[0],
            feature_names=input_data.columns
        ),
        show=False
    )

    st.pyplot(fig)

    # ---------------------
    # Download Report
    # ---------------------
    report = pd.DataFrame({
        "Living Area":[gr_liv_area],
        "Bedrooms":[bedrooms],
        "Bathrooms":[full_bath],
        "Garage":[garage_cars],
        "House Age":[house_age],
        "Location":[location],
        "Predicted Price":[prediction[0]]
    })

    st.download_button(
        "Download Prediction Report",
        report.to_csv(index=False),
        "prediction.csv",
        "text/csv"
    )

# ---------------------
# Feature Importance
# ---------------------
if hasattr(model, "feature_importances_"):

    importance = model.feature_importances_

    features = model.feature_names_in_

    importance_df = pd.DataFrame({
        "Feature":features,
        "Importance":importance
    }).sort_values("Importance", ascending=False)

    st.subheader("Top Features Affecting House Price")

    st.bar_chart(
        importance_df.set_index("Feature").head(10)
    )

# ---------------------
# Dataset Visualization
# ---------------------
st.subheader("House Price Distribution (Dataset)")

data = pd.read_csv("train.csv")

fig, ax = plt.subplots()

ax.hist(data["SalePrice"], bins=50, color="skyblue", edgecolor="black")

ax.set_xlabel("House Price")

ax.set_ylabel("Number of Houses")

st.pyplot(fig)
st.subheader("Dataset Preview")
st.dataframe(data.head())
# ---------------------
# Model Info
# ---------------------
st.markdown("---")

st.subheader("Model Information")

st.info("""
Algorithm: Random Forest Regressor  
Training Dataset: Kaggle House Prices Dataset  
Evaluation Metric: RMSE  
Purpose: Predict house sale price based on property features.
""")