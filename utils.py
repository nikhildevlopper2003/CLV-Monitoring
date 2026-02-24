import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from sklearn.utils import resample

# -----------------------------------
# Cook's Distance Outlier Detection
# -----------------------------------
def remove_influential_points(df, target_col):

    X = df.drop(target_col, axis=1)
    y = df[target_col]

    X_const = sm.add_constant(X)
    model = sm.OLS(y, X_const).fit()

    influence = model.get_influence()
    cooks = influence.cooks_distance[0]

    threshold = 4 / len(df)
    df_clean = df[cooks < threshold]

    return df_clean


# -----------------------------------
# Bootstrap Coefficient Stability
# -----------------------------------
def bootstrap_coefficients(model_class, X, y, n_bootstrap=100):

    coefs = []

    for _ in range(n_bootstrap):
        X_resampled, y_resampled = resample(X, y)

        model = model_class()
        model.fit(X_resampled, y_resampled)

        if hasattr(model, "coef_"):
            coefs.append(model.coef_)

    return np.array(coefs)


# -----------------------------------
# Coefficient Stability Plot
# -----------------------------------
def plot_coefficient_distribution(coefs, feature_names):

    fig, ax = plt.subplots(figsize=(10,5))

    for i, feature in enumerate(feature_names):
        ax.hist(coefs[:, i], alpha=0.4, label=feature)

    ax.legend()
    return fig