import numpy as np
import pandas as pd

np.random.seed(42)

n = 2000

# Features
purchase_frequency = np.random.gamma(2, 2, n)
avg_order_value = np.random.normal(50, 15, n)
tenure_months = np.random.exponential(12, n)
discount_usage = np.random.beta(2, 5, n) * 100
support_calls = np.random.poisson(2, n)

# Heavy-tailed CLV (log-normal behavior)
clv = (
    10 * purchase_frequency +
    3 * avg_order_value +
    5 * tenure_months -
    2 * discount_usage -
    8 * support_calls +
    np.random.normal(0, 100, n)
)

# Inject extreme outliers
outlier_indices = np.random.choice(n, size=30)
clv[outlier_indices] *= 5

df = pd.DataFrame({
    "purchase_frequency": purchase_frequency,
    "avg_order_value": avg_order_value,
    "tenure_months": tenure_months,
    "discount_usage": discount_usage,
    "support_calls": support_calls,
    "CLV": clv
})

df.to_csv("data/clv_data.csv", index=False)

print("CLV dataset generated at data/clv_data.csv")