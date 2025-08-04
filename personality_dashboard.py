import streamlit as st
import joblib
import numpy as np

# Import the model and scaler
model = joblib.load("logistic_model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("🧠 Personality Type Prediction (Introvert vs Extrovert)")
st.write("Answer the questions below and let's predict your personality type!")

# Take inputs from user.
stage_fear = st.selectbox("Do you have stage fear?", ["Yes", "No"])
drained = st.selectbox("Do you feel drained after socializing?", ["Yes", "No"])
spent_alone = st.slider("Average time spent alone per day (hours)", 0, 24, 4)
friends = st.slider("Number of close friends", 0, 50, 5)
social_events = st.slider("Social events attended per month", 0, 20, 2)
going_outside = st.slider("Days you go outside per week", 0, 7, 3)
posting = st.slider("How often do you post on social media per week", 0, 30, 5)

if st.button("Predict"):
    # Convert categorical features into binary variable (0-1)
    cat_features = np.array([
        1 if stage_fear == "Yes" else 0,
        1 if drained == "Yes" else 0
    ]).reshape(1, -1)

    # Prepare the numerical features. 
    num_features = np.array([
        spent_alone,
        friends,
        social_events,
        going_outside,
        posting
    ]).reshape(1, -1)

    # Scale them.
    scaled_num_features = scaler.transform(num_features)

    # Concatenate the inputs
    input_data = np.hstack([cat_features, scaled_num_features])

    # To predict the person is introvert or extrovert
    pred = model.predict(input_data)[0]
    proba = model.predict_proba(input_data)[0][pred]

    if pred == 1:
        st.success(f"🟢 You are more likely an **Extrovert**! (Confidence: {proba:.2%})")
    else:
        st.success(f"🔵 You are more likely an **Introvert**! (Confidence: {proba:.2%})")
