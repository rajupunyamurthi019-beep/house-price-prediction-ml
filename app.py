"""
Streamlit web application for the House Price Prediction project.

Run after training:
    streamlit run app.py
"""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "house_price_model.joblib"

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="centered",
)

st.title("🏠 House Price Prediction")
st.write(
    "Enter the property details below. The trained machine-learning pipeline "
    "will estimate the house price."
)

if not MODEL_PATH.exists():
    st.warning("The trained model is not available yet.")
    st.code("python src/train.py\nstreamlit run app.py", language="bash")
    st.stop()

model_bundle = joblib.load(MODEL_PATH)
pipeline = model_bundle["pipeline"]
feature_ranges = model_bundle["feature_ranges"]
neighborhoods = model_bundle["neighborhoods"]

st.caption(f"Selected model: {model_bundle['model_name']}")

with st.form("house_details"):
    st.subheader("Property details")

    col1, col2 = st.columns(2)
    with col1:
        square_feet = st.number_input(
            "Square feet",
            min_value=1,
            value=int(feature_ranges["SquareFeet"]["median"]),
            step=50,
        )
        bedrooms = st.number_input("Bedrooms", min_value=1, max_value=20, value=3, step=1)
    with col2:
        bathrooms = st.number_input("Bathrooms", min_value=1, max_value=20, value=2, step=1)
        year_built = st.number_input(
            "Year built",
            min_value=1800,
            max_value=2100,
            value=int(feature_ranges["YearBuilt"]["median"]),
            step=1,
        )

    neighborhood = st.selectbox(
        "Neighborhood",
        options=neighborhoods if neighborhoods else ["Rural", "Suburb", "Urban"],
    )

    submitted = st.form_submit_button("Predict house price", type="primary")

if submitted:
    input_df = pd.DataFrame(
        [
            {
                "SquareFeet": square_feet,
                "Bedrooms": bedrooms,
                "Bathrooms": bathrooms,
                "Neighborhood": neighborhood,
                "YearBuilt": year_built,
            }
        ]
    )
    prediction = float(pipeline.predict(input_df)[0])
    st.success(f"Estimated house price: {prediction:,.2f}")
    st.caption(
        "This is a model estimate based on patterns in the supplied dataset, "
        "not a certified property valuation."
    )
