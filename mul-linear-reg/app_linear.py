import streamlit as st
import numpy as np

from backend import train_model

st.set_page_config(page_title="Multiple Linear Regression", layout="centered")

# Load CSS
with open("style.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Cache backend
@st.cache_resource
def load_model():
    return train_model()

model, scaler, df, feature_names, r2, rmse = load_model()
st.markdown(
    '<div class=" brand-tag">vecna solutions</div>',
    unsafe_allow_html=True
)
# Header
st.markdown(
    """
    <div class="card">
        <h1>Multiple Linear Regression</h1>
        <p>Predict <b>Tip Amount</b> using multiple features</p>
    </div>
    """,
    unsafe_allow_html=True
)

# Dataset preview
st.subheader("Dataset Preview")
st.dataframe(df.head())

# Metrics
col1, col2 = st.columns(2)
col1.metric("R² Score", f"{r2:.3f}")
col2.metric("RMSE", f"{rmse:.2f}")

# User inputs
st.subheader("Enter Details")

total_bill = st.number_input("Total Bill", min_value=0.0)
size = st.number_input("Table Size", min_value=1, step=1)

day = st.selectbox("Day", ["Fri", "Sat", "Sun"])
time = st.selectbox("Time", ["Lunch", "Dinner"])

# Encode input
input_data = np.array([[
    total_bill,
    size,
    1 if day == "Fri" else 0,
    1 if day == "Sat" else 0,
    1 if day == "Sun" else 0,
    1 if time == "Dinner" else 0
]])

# Prediction
if st.button("Predict Tip"):
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)

    st.markdown(
        f"""
        <div class="prediction-box">
            Predicted Tip: ₹{prediction[0]:.2f}
        </div>
        """,
        unsafe_allow_html=True
    )
