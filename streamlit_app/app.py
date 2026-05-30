from __future__ import annotations

import os
import requests
import pandas as pd
import streamlit as st

st.set_page_config(page_title="UK Food Price Pressure Predictor", page_icon="🥫", layout="wide")

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.title("🥫 UK Food Price Pressure Predictor")
st.caption("Public-good ML demo: predict short-term UK food price pressure using public ONS CPI data.")

with st.sidebar:
    st.header("Prediction inputs")
    category = st.selectbox(
        "Food category",
        ["food_and_non_alcoholic_beverages", "bread_and_cereals", "milk_cheese_eggs"],
        format_func=lambda x: x.replace("_", " ").title(),
    )
    monthly_spend = st.number_input("Monthly household food spend (£)", min_value=0.0, max_value=5000.0, value=250.0, step=10.0)
    st.info("Version 1 supports UK-level, one-month-ahead predictions.")

if st.button("Predict price pressure", type="primary"):
    payload = {
        "food_category": category,
        "region": "UK",
        "months_ahead": 1,
        "monthly_food_spend": monthly_spend,
    }
    try:
        response = requests.post(f"{API_URL}/predict", json=payload, timeout=20)
        response.raise_for_status()
        result = response.json()
        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted price pressure", f"{result['predicted_price_pressure_pct']}%")
        c2.metric("Risk level", result["risk_level"].upper())
        c3.metric("Confidence", f"{round(result['confidence_score'] * 100)}%")
        st.success(result["charity_planning_signal"].title())
        st.write(result["household_impact_example"])
        st.write(result["explanation"])

        if result.get("top_features"):
            st.subheader("Top model drivers")
            fi = pd.DataFrame(result["top_features"])
            st.bar_chart(fi.set_index("feature"))

        st.caption(result["disclaimer"])
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")

st.divider()
st.subheader("How this helps")
st.write(
    "Councils, food banks, charities, and researchers can use a callable API rather than a notebook. "
    "The project shows a production-style path from public data to a deployed ML service."
)
