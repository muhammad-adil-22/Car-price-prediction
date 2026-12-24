import streamlit as st
import pandas as pd
import numpy as np
import joblib

# -----------------------------
# LOAD MODEL ARTIFACTS
# -----------------------------
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")
features = joblib.load("features.pkl")

st.set_page_config(page_title="Car Price Predictor", layout="centered")

st.title("Used Car Price Prediction App")
st.write("Enter car details to predict selling price")

# -----------------------------
# USER INPUTS
# -----------------------------

name = st.text_input("Car Name")

year = st.slider("Year", 1970, 2026, 2014)

km_driven = st.slider("Kilometers Driven", 0, 500000, 50000, step=1000)

fuel = st.selectbox("Fuel Type", ["Petrol", "Diesel", "CNG", "LPG", "Electric"])

seller_type = st.selectbox("Seller Type", ["Dealer", "Individual"])

transmission = st.selectbox("Transmission", ["Manual", "Automatic"])

owner = st.selectbox("Owner Type", ["First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner"])

mileage = st.slider("Mileage (km/l)", 0.0, 50.0, 18.0, step=0.5)

engine = st.slider("Engine (CC)", 500, 10000, 1200, step=50)

max_power = st.slider("Max Power (bhp)", 0.0, 1800.0, 100.0, step=1.0)

seats = st.number_input("Seats", 2, 10, 5)

# -----------------------------
# PREDICTION BUTTON
# -----------------------------
if st.button("Predict Price"):

    # base input dictionary
    input_dict = {
        "year": year,
        "km_driven": km_driven,
        "mileage(km/ltr/kg)": mileage,
        "engine": engine,
        "max_power": max_power,
        "seats": seats
    }

    # create dataframe
    input_df = pd.DataFrame([input_dict])

    # add missing feature columns (from training)
    for col in features:
        if col not in input_df.columns:
            input_df[col] = 0

    # encode categorical manually (same as training dummy style)
    input_df = pd.get_dummies(input_df)

    # align columns with training data
    input_df = input_df.reindex(columns=features, fill_value=0)

    # scale
    input_scaled = scaler.transform(input_df)

    # predict
    prediction = model.predict(input_scaled)

    # if you used log transform in training
    price = np.expm1(prediction[0])

    st.success(f"Estimated Price: {price:,.2f} /-")