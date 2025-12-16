import streamlit as st
import joblib
import pandas as pd
import os


@st.cache_resource
def load_model():
    project_root = os.path.dirname(os.path.dirname(__file__))
    model_path = os.path.join(project_root, "outputs", "house_price_model.joblib")
    return joblib.load(model_path)


st.set_page_config(page_title="House Price Predictor", layout="centered")

st.title("🏠 House Price Prediction App")
st.write("Enter the house details to predict the price.")

model = load_model()

# Input fields
med_inc = st.number_input("Median Income", min_value=0.0, value=5.0)
house_age = st.number_input("House Age", min_value=0.0, value=20.0)
ave_rooms = st.number_input("Average Rooms", min_value=0.0, value=5.0)
ave_bedrms = st.number_input("Average Bedrooms", min_value=0.0, value=1.0)
population = st.number_input("Population", min_value=0.0, value=300.0)
ave_occup = st.number_input("Average Occupancy", min_value=0.0, value=3.0)
latitude = st.number_input("Latitude", value=34.0)
longitude = st.number_input("Longitude", value=-118.0)

if st.button("Predict Price"):
    input_df = pd.DataFrame([{
        "MedInc": med_inc,
        "HouseAge": house_age,
        "AveRooms": ave_rooms,
        "AveBedrms": ave_bedrms,
        "Population": population,
        "AveOccup": ave_occup,
        "Latitude": latitude,
        "Longitude": longitude
    }])

    prediction = model.predict(input_df)[0]
    st.success(f"🏷 Predicted House Price: ${prediction * 100000:,.0f}")
