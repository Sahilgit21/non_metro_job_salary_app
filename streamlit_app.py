import streamlit as st
import pandas as pd
import numpy as np
import joblib  # or pickle

# Load your trained model and any encoders/scalers
model = joblib.load("random_forest_model.pkl")  # save your model as .pkl
selected_features = joblib.load("selected_features.pkl")  # optional

st.title("🏡 House Price Prediction (Random Forest)")

st.markdown("Enter feature values below:")

# Example input fields (customize as per your dataset)
feature1 = st.number_input("Feature 1", value=0.0)
feature2 = st.number_input("Feature 2", value=0.0)
feature3 = st.number_input("Feature 3", value=0.0)
# ... add all features your model uses

# Collect inputs into a DataFrame
input_df = pd.DataFrame([[feature1, feature2, feature3]], columns=["feature1", "feature2", "feature3"])

# Predict
if st.button("Predict"):
    prediction = model.predict(input_df)[0]
    st.success(f"Predicted Value: ₹ {prediction:,.2f}")
