import streamlit as st
import matplotlib.pyplot as plt
import os
import streamlit as st

from backend import train_model

# Page config
st.set_page_config(page_title="Linear Regression", layout="centered")


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSS_PATH = os.path.join(BASE_DIR, "style.css")

with open(CSS_PATH) as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


# Train model (backend call)
model, scaler, df, r2, rmse = train_model()


st.markdown(
    '<div class=" brand-tag">vecna solutions</div>',
    unsafe_allow_html=True
)
# Header Card
st.markdown(
    """
    <div class="card">
        <h1>Simple Linear Regression</h1>
        <p>Predict <b>Tip Amount</b> from <b>Total Bill</b> using Machine Learning</p>
    </div>
    """,
    unsafe_allow_html=True
)

# Dataset Preview
st.subheader("Dataset Preview")
st.dataframe(df.head())

# Metrics
col1, col2 = st.columns(2)
col1.metric("R² Score", f"{r2:.3f}")
col2.metric("RMSE", f"{rmse:.2f}")

# Plot
st.subheader("Tip vs Total Bill")
fig, ax = plt.subplots()
ax.scatter(df["total_bill"], df["tip"])
ax.plot(
    df["total_bill"],
    model.predict(scaler.transform(df[["total_bill"]])),
    color="red"
)
ax.set_xlabel("Total Bill")
ax.set_ylabel("Tip")
st.pyplot(fig)

# Prediction
st.subheader("Tip Prediction")

bill = st.slider(
    "Select Total Bill Amount",
    min_value=float(df["total_bill"].min()),
    max_value=float(df["total_bill"].max()),
    value=float(df["total_bill"].mean()),
    step=1.0
)

bill_scaled = scaler.transform([[bill]])
tip_pred = model.predict(bill_scaled)

st.markdown(
    f"""
    <div class="prediction-box">
        Predicted Tip: ${tip_pred[0]:.2f}
    </div>
    """,
    unsafe_allow_html=True
)
