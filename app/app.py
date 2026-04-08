import streamlit as st
import pandas as pd
import joblib
import sys
import os

# allow importing from src folder
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from train_model import prepare_features

# load model, scaler, encoders, and feature columns
model = joblib.load("models/churn_model.pkl")
scaler = joblib.load("models/scaler.pkl")
encoders = joblib.load("models/encoders.pkl")
feature_columns = joblib.load("models/feature_columns.pkl")

# load training data to get defaults
train_df = pd.read_csv("data/processed/clean_customer_churn.csv")

st.title("Customer Churn Prediction")

st.write("Enter customer information to predict whether they will churn.")

# user inputs
tenure = st.slider("Tenure (Months)", 0, 72, 12)

monthly_charges = st.number_input("Monthly Charges", value=50.0)

contract = st.selectbox(
    "Contract Type",
    ["Month-to-month", "One year", "Two year"]
)

tech_support = st.selectbox(
    "Tech Support",
    ["Yes", "No"]
)

internet_service = st.selectbox(
    "Internet Service",
    ["DSL", "Fiber optic", "No"]
)

partner = st.selectbox(
    "Partner",
    ["Yes", "No"]
)

dependents = st.selectbox(
    "Dependents",
    ["Yes", "No"]
)

# prediction button
if st.button("Predict Churn"):

    # Create input dataframe with all columns in the correct order
    input_dict = {}
    
    # Get defaults from training data and keep column order
    for col in train_df.columns:
        if col != "churn label":
            input_dict[col] = train_df[col].mode()[0] if len(train_df[col].mode()) > 0 else train_df[col].iloc[0]
    
    # Override with user-provided values
    input_dict["tenure months"] = tenure
    input_dict["monthly charges"] = monthly_charges
    input_dict["contract"] = contract
    input_dict["tech support"] = tech_support
    input_dict["internet service"] = internet_service
    input_dict["partner"] = partner
    input_dict["dependents"] = dependents
    
    # Create dataframe with correct column order
    input_df = pd.DataFrame([input_dict])
    input_df = input_df[train_df.columns.difference(["churn label"])]
    
    # Add dummy churn label for preprocessing
    input_df["churn label"] = "No"
    
    # Prepare features using saved encoders
    X, _, _ = prepare_features(input_df, encoders=encoders, fit_encoders=False)
    
    # Ensure columns are in the correct order for scaler
    X = X[feature_columns]
    
    # Scale using saved scaler
    X_scaled = scaler.transform(X)
    
    prediction = model.predict(X_scaled)
    
    if prediction[0] == 1:
        st.error("⚠ Customer is likely to churn")
    else:
        st.success("✅ Customer is likely to stay")