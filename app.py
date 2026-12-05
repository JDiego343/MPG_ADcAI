import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Set page configuration
st.set_page_config(
    page_title="MPG Predictor App",
    page_icon="🚗",
    layout="centered"
)

# App title and description
st.title("🚗 Vehicle Fuel Efficiency (MPG) Predictor")
st.write("""
This web application estimates a vehicle's fuel efficiency in **Miles Per Gallon (MPG)** 
using a trained **Random Forest Regressor** model pipeline.
""")

# Load the pre-trained model pipeline
# The pipeline automatically handles scaling (acceleration, weight, cylinders) and One-Hot Encoding (origin)
@st.cache_resource
def load_model():
    return joblib.load('RandomForest_MPG_Regress.joblib')

try:
    pipeline = load_model()
    st.success("Model pipeline loaded successfully!")
except Exception as e:
    st.error(f"Error loading the model pipeline: {e}")
    st.stop()

st.subheader("Enter Vehicle Specifications")

# User Inputs
col1, col2 = st.columns(2)

with col1:
    cylinders = st.selectbox(
        "Number of Cylinders",
        options=[3, 4, 5, 6, 8],
        index=1, # Default to 4 cylinders
        help="The number of cylinders in the vehicle's engine."
    )
    
    weight = st.slider(
        "Weight (lbs)",
        min_value=1500,
        max_value=5500,
        value=2800,
        step=50,
        help="The total weight of the vehicle in pounds."
    )

with col2:
    acceleration = st.slider(
        "Acceleration (0-60 mph time in seconds)",
        min_value=8.0,
        max_value=25.0,
        value=15.5,
        step=0.1,
        help="Time taken to accelerate from 0 to 60 mph."
    )
    
    origin = st.selectbox(
        "Country of Origin",
        options=["usa", "japan", "europe"],
        index=0,
        help="The region where the vehicle was manufactured."
    )

# Predict button
if st.button("Predict MPG", type="primary"):
    # Create a DataFrame with the exact column structure of the original training data
    input_data = pd.DataFrame({
        'cylinders': [cylinders],
        'weight': [weight],
        'acceleration': [acceleration],
        'origin': [origin]
    })
    
    # Make prediction
    try:
        prediction = pipeline.predict(input_data)[0]
        
        st.markdown("--- ")
        st.subheader("Prediction Result:")
        st.metric(
            label="Estimated Fuel Efficiency",
            value=f"{prediction:.2f} MPG"
        )
        
        # Contextual feedback based on predicted values
        if prediction < 18:
            st.warning("⚠️ This vehicle has relatively low fuel efficiency.")
        elif prediction >= 18 and prediction < 30:
            st.info("ℹ️ This vehicle has average fuel efficiency.")
        else:
            st.success("🌿 This vehicle is highly fuel-efficient!")
            
    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")
