import streamlit as st
from src.predict import PredictPipeline

# Page Title
st.set_page_config(page_title="House Price Prediction", page_icon="🏠")

st.title("🏠 California House Price Prediction")

st.write("Enter the house details below to predict the price.")

# User Inputs
medinc = st.number_input("Median Income", value=3.5)
houseage = st.number_input("House Age", value=25.0)
averooms = st.number_input("Average Rooms", value=5.0)
avebedrms = st.number_input("Average Bedrooms", value=1.0)
population = st.number_input("Population", value=1000.0)
aveoccup = st.number_input("Average Occupancy", value=3.0)
latitude = st.number_input("Latitude", value=34.0)
longitude = st.number_input("Longitude", value=-118.0)

if st.button("Predict House Price"):

    features = [
        medinc,
        houseage,
        averooms,
        avebedrms,
        population,
        aveoccup,
        latitude,
        longitude,
    ]

    pipeline = PredictPipeline()
    prediction = pipeline.predict(features)

    st.success(f"Predicted House Price: {prediction:.3f}")