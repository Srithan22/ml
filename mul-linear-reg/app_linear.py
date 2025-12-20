import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import os

from backend import train_model

st.set_page_config(page_title="Multiple Linear Regression", layout="centered")

# Load CSS safely
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE_DIR, "style.css")) as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Cache backend
@st.cache_resource
def load_model():
    return train_model()

model, scaler, df, feature_names, r2, rmse = load_model()

# Brand tag
st.markdown('<div class="brand-tag">vecna solutions</div>', unsafe_allow_html=True)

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

# Dataset
st.subheader("Dataset Preview")
st.dataframe(df.head())

# Metrics
c1, c2 = st.columns(2)
c1.metric("R² Score", f"{r2:.3f}")
c2.metric("RMSE", f"{rmse:.2f}")

# Inputs
st.subheader("Enter Details")

total_bill = st.number_input("Total Bill", min_value=0.0)
size = st.number_input("Table Size", min_value=1, step=1)
day = st.selectbox("Day", ["Fri", "Sat", "Sun"])
time = st.selectbox("Time", ["Lunch", "Dinner"])

input_data = np.array([[
    total_bill,
    size,
    1 if day == "Fri" else 0,
    1 if day == "Sat" else 0,
    1 if day == "Sun" else 0,
    1 if time == "Dinner" else 0
]])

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

# ------------------------------
# 📈 MULTIPLE LR → LINEAR LOOK
# ------------------------------

bill_range = np.linspace(df["total_bill"].min(), df["total_bill"].max(), 100)

mean_vals = df.mean(numeric_only=True)

X_line = np.column_stack([
    bill_range,
    np.full_like(bill_range, mean_vals["size"]),
    np.full_like(bill_range, mean_vals.get("day_Fri", 0)),
    np.full_like(bill_range, mean_vals.get("day_Sat", 0)),
    np.full_like(bill_range, mean_vals.get("day_Sun", 0)),
    np.full_like(bill_range, mean_vals.get("time_Dinner", 0))
])

X_line_scaled = scaler.transform(X_line)
y_line = model.predict(X_line_scaled)

fig, ax = plt.subplots()
ax.scatter(df["total_bill"], df["tip"], alpha=0.35)
ax.plot(bill_range, y_line, color="red", linewidth=3)
ax.set_xlabel("Total Bill")
ax.set_ylabel("Tip")
ax.set_title("Multiple Linear Regression (Visualized as Linear)")

st.pyplot(fig)
