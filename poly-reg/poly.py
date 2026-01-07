import pandas as pd


def load_data(path="Position_Salaries.csv"):
    """Load dataset and return dataframe, X, y"""
    df = pd.read_csv(path)
    X = df.iloc[:, 1:-1].values
    y = df.iloc[:, -1].values
    return df, X, y


def train_models(X, y, degree=4):
    """Train linear and polynomial regression models and return them."""
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import PolynomialFeatures
    lin_reg = LinearRegression()
    lin_reg.fit(X, y)
    poly_reg = PolynomialFeatures(degree=degree)
    X_poly = poly_reg.fit_transform(X)
    lin_reg_2 = LinearRegression()
    lin_reg_2.fit(X_poly, y)
    return lin_reg, poly_reg, lin_reg_2


if __name__ == "__main__":
    dataset, X, y = load_data()
    print("Dataset Preview:")
    print(dataset.head())
    lin_reg, poly_reg, lin_reg_2 = train_models(X, y)
    print("✅ Models Trained Successfully!")