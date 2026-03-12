import streamlit as st
import pandas as pd
import numpy as np
import pickle

# --- Load the trained model and label encoding mappings ---

# Load the best XGBoost model
with open('best_xgboost_model.pkl', 'rb') as file:
    best_xgb_model = pickle.load(file)

# Define the label encoding mappings based on the original data and how it was encoded
# These were derived from observing df.unique() before and after encoding
SLEEP_QUALITY_MAP = {'average': 0, 'good': 1, 'poor': 2}
STUDY_METHOD_MAP = {'coaching': 0, 'group study': 1, 'self-study': 2, 'online videos': 3}
FACILITY_RATING_MAP = {'high': 0, 'low': 1, 'medium': 2}

# --- Streamlit App Layout ---
st.set_page_config(page_title="Exam Score Predictor", layout="centered")
st.title("🧠 Exam Score Predictor")
st.markdown("Enter the student's characteristics to predict their exam score.")

# --- Input Fields ---

st.header("Student Characteristics")

# Numerical Inputs
study_hours = st.slider('Study Hours (per day)', min_value=0.0, max_value=10.0, value=4.0, step=0.1)
class_attendance = st.slider('Class Attendance (%)', min_value=0.0, max_value=100.0, value=75.0, step=0.1)
sleep_hours = st.slider('Sleep Hours (per night)', min_value=0.0, max_value=12.0, value=7.0, step=0.1)

# Categorical Inputs (using selectbox and mappings)
sleep_quality_display = st.selectbox('Sleep Quality', list(SLEEP_QUALITY_MAP.keys()))
study_method_display = st.selectbox('Study Method', list(STUDY_METHOD_MAP.keys()))
facility_rating_display = st.selectbox('Facility Rating', list(FACILITY_RATING_MAP.keys()))

# --- Prediction ---

if st.button('Predict Exam Score'):
    # Encode categorical inputs
    sleep_quality_encoded = SLEEP_QUALITY_MAP[sleep_quality_display]
    study_method_encoded = STUDY_METHOD_MAP[study_method_display]
    facility_rating_encoded = FACILITY_RATING_MAP[facility_rating_display]

    # Create a DataFrame for prediction, ensure column order matches X_train
    # The columns used for X were: 'study_hours', 'class_attendance', 'sleep_hours', 'sleep_quality', 'study_method', 'facility_rating'
    input_data = pd.DataFrame([{
        'study_hours': study_hours,
        'class_attendance': class_attendance,
        'sleep_hours': sleep_hours,
        'sleep_quality': sleep_quality_encoded,
        'study_method': study_method_encoded,
        'facility_rating': facility_rating_encoded
    }])

    # Make prediction
    prediction = best_xgb_model.predict(input_data)[0]

    st.success(f"Predicted Exam Score: {prediction:.2f}")

st.markdown("--- Built with 💖 by Shiva ---")