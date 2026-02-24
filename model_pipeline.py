import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso,
    ElasticNet,
    HuberRegressor,
    PoissonRegressor
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

import statsmodels.api as sm


# -------------------------------------------------
# Detect Retail Schema
# -------------------------------------------------
def detect_retail_columns(df):

    cols_lower = [c.lower() for c in df.columns]

    quantity_col = next((df.columns[i] for i, c in enumerate(cols_lower) if "quantity" in c), None)
    price_col = next((df.columns[i] for i, c in enumerate(cols_lower) if "price" in c), None)
    customer_col = next((df.columns[i] for i, c in enumerate(cols_lower) if "customer" in c), None)
    invoice_col = next((df.columns[i] for i, c in enumerate(cols_lower) if "invoice" in c or "order" in c), None)
    date_col = next((df.columns[i] for i, c in enumerate(cols_lower) if "date" in c), None)

    return quantity_col, price_col, customer_col, invoice_col, date_col


# -------------------------------------------------
# RFM Feature Engineering
# -------------------------------------------------
def build_rfm_features(df):

    quantity_col, price_col, customer_col, invoice_col, date_col = detect_retail_columns(df)

    if not all([quantity_col, price_col, customer_col, date_col]):
        raise ValueError("Dataset must contain quantity, price, customer, and date columns.")

    df = df[df[quantity_col] > 0]
    df = df.dropna(subset=[customer_col])

    df[date_col] = pd.to_datetime(df[date_col])
    df["Revenue"] = df[quantity_col] * df[price_col]

    snapshot_date = df[date_col].max()

    rfm = df.groupby(customer_col).agg({
        date_col: [
            lambda x: (snapshot_date - x.max()).days,
            lambda x: (x.max() - x.min()).days
        ],
        invoice_col: "count" if invoice_col else "size",
        "Revenue": ["sum", "mean"]
    })

    rfm.columns = ["Recency", "Tenure", "Frequency", "TotalRevenue", "AvgRevenue"]
    rfm.reset_index(inplace=True)

    rfm["RevenuePerDay"] = rfm["TotalRevenue"] / (rfm["Tenure"] + 1)
    rfm["CLV"] = np.log1p(rfm["TotalRevenue"])

    return rfm


# -------------------------------------------------
# Outlier Methods
# -------------------------------------------------
def apply_outlier_method(df, method):

    df = df.copy()

    if method == "None":
        return df

    X = df.select_dtypes(include=["number"])

    if method == "IQR":
        Q1 = X.quantile(0.25)
        Q3 = X.quantile(0.75)
        IQR = Q3 - Q1
        mask = ~((X < (Q1 - 1.5 * IQR)) | (X > (Q3 + 1.5 * IQR))).any(axis=1)
        return df[mask]

    if method == "Z-Score":
        z_scores = np.abs((X - X.mean()) / X.std())
        mask = (z_scores < 3).all(axis=1)
        return df[mask]

    if method == "Cook's Distance":
        X_model = sm.add_constant(X.drop("CLV", axis=1))
        y_model = X["CLV"]
        model = sm.OLS(y_model, X_model).fit()
        influence = model.get_influence()
        cooks = influence.cooks_distance[0]
        threshold = 4 / len(df)
        return df[cooks < threshold]

    return df


# -------------------------------------------------
# Train Models
# -------------------------------------------------
def train_models(rfm_df, test_size=0.2, alpha=1.0, scaling="Standard"):

    X = rfm_df.drop(["CLV"], axis=1).select_dtypes(include=["number"])
    y = rfm_df["CLV"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    scaler = StandardScaler() if scaling == "Standard" else RobustScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "OLS": LinearRegression(),
        "Ridge": Ridge(alpha=alpha),
        "Lasso": Lasso(alpha=alpha, max_iter=10000),
        "ElasticNet": ElasticNet(alpha=alpha, max_iter=10000),
        "Huber": HuberRegressor(),
        "Poisson": PoissonRegressor(),
        "KNN": KNeighborsRegressor(n_neighbors=5),
        "RandomForest": RandomForestRegressor(n_estimators=100, random_state=42)
    }

    results = []

    for name, model in models.items():

        try:
            model.fit(X_train_scaled, y_train)

            train_preds = model.predict(X_train_scaled)
            test_preds = model.predict(X_test_scaled)

            train_rmse = np.sqrt(mean_squared_error(y_train, train_preds))
            test_rmse = np.sqrt(mean_squared_error(y_test, test_preds))

            train_r2 = r2_score(y_train, train_preds)
            test_r2 = r2_score(y_test, test_preds)

            cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring="r2")

            results.append([
                name,
                train_rmse,
                test_rmse,
                train_r2,
                test_r2,
                cv_scores.mean()
            ])

        except Exception:
            continue

    results_df = pd.DataFrame(
        results,
        columns=["Model", "Train RMSE", "Test RMSE", "Train R2", "Test R2", "CV R2"]
    )

    return results_df, X_train_scaled, y_train