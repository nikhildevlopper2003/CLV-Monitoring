import streamlit as st
import pandas as pd
import numpy as np

from model_pipeline import (
    build_rfm_features,
    train_models,
    apply_outlier_method
)

# -------------------------------------------------
# Page Config
# -------------------------------------------------
st.set_page_config(layout="wide")
st.title("Advanced CLV Modeling Lab")
st.markdown("### RFM • Multiple Models • Robust Distance Methods • Cross Validation")


# -------------------------------------------------
# Session State Initialization
# -------------------------------------------------
if "model_results" not in st.session_state:
    st.session_state.model_results = None

if "last_params" not in st.session_state:
    st.session_state.last_params = None


# -------------------------------------------------
# Sidebar Controls
# -------------------------------------------------
st.sidebar.header("Configuration")

test_size = st.sidebar.slider("Test Size", 0.1, 0.4, 0.2)
alpha = st.sidebar.slider("Alpha (Regularization)", 0.01, 10.0, 1.0)

outlier_method = st.sidebar.selectbox(
    "Outlier Method",
    ["None", "IQR", "Z-Score", "Cook's Distance"]
)

scaling_method = st.sidebar.selectbox(
    "Scaling Method",
    ["Standard", "Robust"]
)

current_params = (
    test_size,
    alpha,
    outlier_method,
    scaling_method
)


# -------------------------------------------------
# File Upload
# -------------------------------------------------
uploaded_file = st.file_uploader(
    "Upload Retail Dataset (CSV or Excel)",
    type=["csv", "xlsx"]
)


# -------------------------------------------------
# Detect Parameter Change
# -------------------------------------------------
if st.session_state.last_params is None:
    params_changed = True
else:
    params_changed = current_params != st.session_state.last_params


# -------------------------------------------------
# Run Button (enabled only when params changed)
# -------------------------------------------------
run_button = st.button(
    "🔄 Run Modeling",
    disabled=not params_changed
)


# -------------------------------------------------
# Main Logic
# -------------------------------------------------
if uploaded_file:

    if uploaded_file.name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)

    st.subheader("Raw Data Preview")

    # Fix Arrow serialization issues
    df_display = df.copy()

    for col in df_display.select_dtypes(include=["object"]).columns:
        df_display[col] = df_display[col].astype(str)

    st.dataframe(df_display.head())

    if run_button:

        with st.spinner("Processing and training models..."):

            rfm_df = build_rfm_features(df)
            rfm_df = apply_outlier_method(rfm_df, outlier_method)

            results_df, X_train, y_train = train_models(
                rfm_df,
                test_size=test_size,
                alpha=alpha,
                scaling=scaling_method
            )

            st.session_state.model_results = {
                "rfm_df": rfm_df,
                "results_df": results_df
            }

            st.session_state.last_params = current_params


    # -------------------------------------------------
    # Display Stored Results
    # -------------------------------------------------
    if st.session_state.model_results:

        results = st.session_state.model_results

        st.subheader("RFM Feature Engineered Data")
        st.write(f"Rows after outlier handling: {len(results['rfm_df'])}")
        st.dataframe(results["rfm_df"].head())

        st.subheader("Model Performance Comparison")
        st.dataframe(results["results_df"])

else:
    st.info("Upload dataset to begin.")