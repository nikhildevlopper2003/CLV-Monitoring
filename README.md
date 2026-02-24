# Advanced Customer Lifetime Value (CLV) Modeling Lab

An interactive experimentation platform for robust Customer Lifetime Value modeling using RFM feature engineering, multiple regression techniques, cross-validation, and advanced outlier handling — built with Streamlit and Scikit-learn.

---

## 🚀 Project Overview

This project is a production-style ML experimentation lab designed to:

* Transform raw transactional retail data into predictive RFM features
* Apply robust statistical and distance-based outlier detection
* Compare multiple regression models under controlled preprocessing
* Evaluate generalization using Train/Test split and Cross-Validation
* Provide an interactive state-controlled modeling dashboard

Unlike basic CLV notebooks, this system is built as a modular, scalable, and reusable ML pipeline.

---

## 🧠 Problem Statement

Customer Lifetime Value (CLV) is a critical metric in marketing analytics, fintech, and e-commerce. However:

* Raw retail data is messy and schema-inconsistent
* Revenue distributions are heavily skewed
* Outliers significantly distort linear models
* Many implementations suffer from data leakage

This project solves these challenges by building a dynamic ingestion pipeline and robust modeling framework.

---

## 🏗 Architecture Overview

### 1️⃣ Data Ingestion Layer

* Accepts CSV or Excel files
* Dynamically detects retail schema
* Automatically identifies:

  * Quantity column
  * Price column
  * Customer column
  * Invoice/Order column
  * Date column

### 2️⃣ Feature Engineering Layer (RFM)

Transforms transactional data into customer-level features:

* **Recency** – Days since last purchase
* **Tenure** – Customer lifespan
* **Frequency** – Purchase count
* **Total Revenue** – Aggregate spend
* **Average Revenue** – Mean transaction value
* **Revenue Per Day** – Revenue velocity
* **Target Variable** – Log-transformed CLV

This prevents circular modeling and stabilizes heavy-tailed revenue distributions.

### 3️⃣ Robustness & Outlier Handling

Supports multiple influence diagnostics:

* None
* IQR Filtering
* Z-Score Filtering
* Cook’s Distance (influence-based)

This allows experimentation with model stability under distribution shifts.

### 4️⃣ Scaling Options

* StandardScaler
* RobustScaler

Robust scaling improves performance under skewed distributions.

### 5️⃣ Model Benchmarking Layer

Implements multiple regression families:

* OLS (Linear Regression)
* Ridge
* Lasso
* ElasticNet
* Huber Regressor (robust)
* Poisson Regressor (count-style revenue)
* KNN Regressor (distance-based)
* Random Forest (non-linear baseline)

---

## 📊 Evaluation Framework

Each model is evaluated using:

* Train RMSE
* Test RMSE
* Train R²
* Test R²
* 5-Fold Cross-Validation R²

This enables:

* Overfitting detection
* Generalization comparison
* Regularization impact analysis

---

## 🧪 Regularization & Stability

The system supports experimentation with:

* Adjustable regularization strength (alpha)
* Multiple scaling strategies
* Different outlier removal techniques
* State-controlled retraining

The dashboard ensures models re-run only when parameters change, improving reproducibility and experimentation clarity.

---

## 🖥 Interactive Dashboard Features

Built using Streamlit with:

* Parameter sliders and dropdowns
* State-aware execution logic
* Data preview with Arrow-safe serialization
* RFM feature inspection
* Model comparison table

The UI mimics a lightweight ML experimentation studio.

---

## 📁 Project Structure

```
clv_modelling/
│
├── app.py                # Streamlit dashboard
├── model_pipeline.py     # Feature engineering + modeling logic
├── utils.py              # Bootstrap + influence utilities
├── requirements.txt      # Dependencies
└── README.md
```

---

## ⚙️ Installation

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

---

## 📦 Dependencies

* streamlit
* pandas
* numpy
* scikit-learn
* statsmodels
* matplotlib
* openpyxl

---

## 🔬 Key Technical Highlights

* Dynamic schema detection for heterogeneous retail datasets
* Log transformation to stabilize heavy-tailed revenue
* Influence-based outlier removal via Cook’s Distance
* Cross-validated model comparison framework
* State-controlled Streamlit retraining logic
* Modular pipeline architecture separating UI and ML logic

---

## 📈 Business Relevance

This system is applicable in:

* Marketing analytics (customer segmentation & retention)
* Fintech revenue modeling
* Subscription forecasting
* E-commerce customer valuation
* Risk-based pricing strategies

---

## 🚀 Future Enhancements

* Time-based forward CLV prediction
* SHAP model interpretability
* Hyperparameter tuning (RidgeCV / GridSearch)
* Residual diagnostics dashboard
* Feature importance visualization
* Downloadable model reports

---

## 🎯 Resume Summary

Advanced CLV Modeling Lab with dynamic RFM feature engineering, multi-model benchmarking, robust outlier diagnostics, and cross-validated generalization analysis, deployed as an interactive Streamlit experimentation platform.

---

## 📜 License

This project is intended for educational and portfolio use.

---

If you are using this project for portfolio or interviews, consider extending it with forward-looking CLV forecasting or explainability tools for added impact.
