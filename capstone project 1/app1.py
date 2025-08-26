import streamlit as st
import pickle
import pandas as pd

# Load trained model
with open("lr_model.pkl", "rb") as f:
    model = pickle.load(f)

# Load dataset to get training feature structure
df = pd.read_csv("manufacturing_dataset_1000_samples.csv")
df = df.drop(columns=["Timestamp"])  # only drop unused column

# Prepare X to extract correct dummy feature names
X = df.drop(columns=["Machine_Type"])
X = pd.get_dummies(X)
feature_names = model.feature_names_in_  # exact features used in training

st.title("⚙️ Manufacturing Machine Type Predictor")
st.write("Enter the parameters below to predict the machine type.")

# Create input fields
user_input = {}
for col in feature_names:
    if col in X.columns and set(X[col].dropna().unique()) <= {0, 1}:
        # binary dummy column
        user_input[col] = st.selectbox(f"{col}", [0, 1])
    else:
        user_input[col] = st.number_input(f"{col}", value=0.0)

# Convert to DataFrame with correct feature order
input_df = pd.DataFrame([user_input])
input_df = input_df.reindex(columns=feature_names, fill_value=0)  # ✅ match model input

# Prediction
if st.button("Predict Machine Type"):
    prediction = model.predict(input_df)[0]
    st.success(f"Predicted Machine Type: **{prediction}**")
