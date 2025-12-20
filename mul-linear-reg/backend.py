import seaborn as sns
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error


def train_model():
    df = sns.load_dataset("tips")

    df = pd.get_dummies(df, columns=["day", "time"], drop_first=True)

    feature_names = [
        "total_bill",
        "size",
        "day_Fri",
        "day_Sat",
        "day_Sun",
        "time_Dinner"
    ]

    X = df[feature_names]
    y = df["tip"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LinearRegression()
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)

    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    return model, scaler, df, feature_names, r2, rmse
