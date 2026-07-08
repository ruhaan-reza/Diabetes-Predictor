import streamlit as st
import numpy as np
import pandas as pd
import joblib

# 1. Load the saved pipeline components
model = joblib.load('DT_diabetes.pkl')
scaler = joblib.load('scaler.pkl')
feature_columns = joblib.load('columns.pkl')

# 2. Set up the Streamlit interface
st.set_page_config(page_title="Diabetes Risk Predictor", layout="centered")
st.title("Diabetes Risk Prediction App")
st.write("Enter the patient's clinical metrics below to predict diabetes risk.")

st.divider()

# 3. Create input form matching your feature columns with normal baseline defaults
col1, col2 = st.columns(2)

with col1:
    # Default set to 0 as requested
    pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=0, step=1)
    # 90-100 mg/dL is a normal fasting glucose baseline
    glucose = st.number_input("Glucose (mg/dL)", min_value=40, max_value=200, value=95)
    # 70-80 mm Hg is a standard normal diastolic blood pressure
    blood_pressure = st.number_input("Blood Pressure (mm Hg)", min_value=40, max_value=130, value=75)
    # ~20mm is a typical normal triceps skin fold thickness
    skin_thickness = st.number_input("Skin Thickness (mm)", min_value=5, max_value=60, value=20)

with col2:
    # Normal fasting insulin level is generally under 15-25 mu U/ml (using 16 as a baseline)
    insulin = st.number_input("Insulin (mu U/ml)", min_value=15, max_value=600, value=16)
    # 22.0 represents a normal, healthy weight BMI range
    bmi = st.number_input("BMI", min_value=18.2, max_value=67.1, value=22.0, format="%.1f")
    # A lower score signifies a clean family history baseline
    dpf = st.number_input("Diabetes Pedigree Function", min_value=0.078, max_value=2.420, value=0.250, format="%.3f")
    age = st.number_input("Age (years)", min_value=21, max_value=90, value=25, step=1)

st.divider()

# 4. Handle prediction when the user clicks the button
if st.button("Predict Diabetes Risk", type="primary"):
    # Create input dictionary using exact saved feature order
    input_data = pd.DataFrame([{
        'Pregnancies': pregnancies,
        'Glucose': glucose,
        'BloodPressure': blood_pressure,
        'SkinThickness': skin_thickness,
        'Insulin': insulin,
        'BMI': bmi,
        'DiabetesPedigreeFunction': dpf,
        'Age': age
    }])[feature_columns]  # Enforces correct column order
    
    # Scale inputs using the loaded training scaler
    input_scaled = scaler.transform(input_data)
    
    # Make prediction
    prediction = model.predict(input_scaled)
    prediction_proba = model.predict_proba(input_scaled)[0][1] if hasattr(model, "predict_proba") else None
    
    # Output the result beautifully
    if prediction[0] == 1:
        st.error(f"⚠️ **High Risk:** The model predicts the patient is **Diabetic**.")
        if prediction_proba is not None:
            st.write(f"Confidence Level: **{prediction_proba * 100:.2f}%**")
    else:
        st.success(f"✅ **Low Risk:** The model predicts the patient is **Non-Diabetic**.")
        if prediction_proba is not None:
            st.write(f"Confidence Level: **{(1 - prediction_proba) * 100:.2f}%**")
