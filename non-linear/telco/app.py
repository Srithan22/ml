import streamlit as st
import pandas as pd

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import os
# ---------------------------------
# App Title
# ---------------------------------
st.title("📊 Customer Churn Prediction (Logistic Regression)")
st.write("This app predicts customer churn using Logistic Regression")

# ---------------------------------
# Load Dataset
# ---------------------------------
@st.cache_data
def load_data():


    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(BASE_DIR, "WA_Fn-UseC_-Telco-Customer-Churn.csv")

    df = pd.read_csv(data_path)

    return df

df = load_data()

# Drop customerID (not useful for prediction)
df.drop("customerID", axis=1, inplace=True)

st.subheader("Dataset Preview")
st.dataframe(df.head())

# ---------------------------------
# Separate Features & Target
# ---------------------------------
target = "Churn"
X = df.drop(target, axis=1)
y = df[target]

# Encode target
y = LabelEncoder().fit_transform(y)

# Encode categorical features
le = LabelEncoder()
for col in X.select_dtypes(include="object").columns:
    X[col] = le.fit_transform(X[col])

# ---------------------------------
# Train-Test Split
# ---------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------------------------
# Feature Scaling
# ---------------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ---------------------------------
# Train Logistic Regression Model
# ---------------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# ---------------------------------
# Predictions & Evaluation
# ---------------------------------
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

st.subheader("📈 Model Performance")
st.write(f"✅ **Accuracy:** {accuracy:.2f}")

st.subheader("Confusion Matrix")
st.write(cm)

st.subheader("Classification Report")
st.text(classification_report(y_test, y_pred))

# ---------------------------------
# Predict New Customer
# ---------------------------------
st.subheader("🔮 Predict Churn for a New Customer")

user_input = {}

for col in X.columns:
    if df[col].dtype == "object":
        user_input[col] = st.selectbox(col, df[col].unique())
    else:
        user_input[col] = st.number_input(
            col,
            min_value=float(df[col].min()),
            max_value=float(df[col].max()),
            value=float(df[col].mean())
        )

input_df = pd.DataFrame([user_input])

# Encode categorical inputs
for col in input_df.select_dtypes(include="object").columns:
    input_df[col] = le.fit_transform(input_df[col])

# Scale input
input_scaled = scaler.transform(input_df)

if st.button("Predict Churn"):
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    if prediction == 1:
        st.error(f"🚨 Customer is likely to CHURN (Probability: {probability:.2f})")
    else:
        st.success(f"✅ Customer is likely to STAY (Probability: {probability:.2f})")
