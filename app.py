import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os

# ============================================================
# Credit Card Fraud Detection — Streamlit App
# ML InnovateX Hackathon
# ============================================================

# --- Page Configuration ---
st.set_page_config(
    page_title="Credit Card Fraud Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Load Artifacts ---
@st.cache_resource
def load_model():
    return joblib.load('fraud_model_lr.pkl')

@st.cache_resource
def load_scaler():
    return joblib.load('scaler.pkl')

@st.cache_resource
def load_features():
    with open('features.json', 'r') as f:
        return json.load(f)

@st.cache_resource
def load_config():
    with open('config.json', 'r') as f:
        return json.load(f)

model = load_model()
scaler = load_scaler()
selected_features = load_features()
config = load_config()

# --- Custom CSS ---
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .result-fraud {
        background-color: #ffcccc;
        border: 2px solid #ff4444;
        border-radius: 10px;
        padding: 20px;
        text-align: center;
        font-size: 1.3rem;
        font-weight: bold;
        color: #cc0000;
    }
    .result-legit {
        background-color: #ccffcc;
        border: 2px solid #44ff44;
        border-radius: 10px;
        padding: 20px;
        text-align: center;
        font-size: 1.3rem;
        font-weight: bold;
        color: #006600;
    }
</style>
""", unsafe_allow_html=True)

# --- Header ---
st.markdown('<div class="main-header">🔍 Credit Card Fraud Detection</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">ML InnovateX Hackathon — Powered by Machine Learning</div>', unsafe_allow_html=True)
st.markdown("---")

# --- Sidebar: Inputs ---
st.sidebar.header("📊 Transaction Details")
st.sidebar.markdown("Enter the PCA-transformed feature values for the transaction below.")

input_data = {}

# Separate Amount from V-features
v_features = [f for f in selected_features if f.startswith('V')]
has_scaled_amount = 'scaled_amount' in selected_features

if has_scaled_amount:
    st.sidebar.markdown("### 💰 Transaction Amount")
    amount_input = st.sidebar.number_input(
        "Amount ($)", min_value=0.0, value=100.0, step=1.0, format="%.2f",
        help="The raw transaction amount in dollars"
    )
    input_data['scaled_amount'] = float(scaler.transform(np.array([[amount_input]]))[0][0])

st.sidebar.markdown("### 🔢 PCA Features")
st.sidebar.markdown("*These are PCA-transformed features (V1-V28) from the original dataset.*")

for feature in v_features:
    input_data[feature] = st.sidebar.number_input(
        f"{feature}", value=0.0, step=0.01, format="%.6f",
        help=f"PCA component {feature}"
    )

# --- Main Content ---
col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("### 🎯 How It Works")
    st.markdown("""
    1. **Enter** the transaction details in the sidebar
    2. **Click** the Predict button below
    3. **View** the fraud probability and prediction

    The model uses **Logistic Regression** trained on the Kaggle Credit Card Fraud dataset
    with **SMOTE** oversampling to handle class imbalance.
    """)

with col2:
    st.markdown("### 📋 Model Info")
    st.info(f"""
    **Model**: Logistic Regression
    **Features Used**: {len(selected_features)}
    **Threshold**: {config.get('threshold', 0.5)}
    """)

st.markdown("---")

# --- Prediction ---
predict_col1, predict_col2, predict_col3 = st.columns([1, 2, 1])
with predict_col2:
    predict_button = st.button("🔎 Predict Transaction", type="primary", use_container_width=True)

if predict_button:
    # Build input DataFrame in the correct feature order
    input_df = pd.DataFrame([input_data])[selected_features]

    # Predict
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0]

    threshold = config.get('threshold', 0.5)
    is_fraud = probability[1] >= threshold

    st.markdown("## 🎯 Prediction Result")

    result_col1, result_col2, result_col3 = st.columns(3)

    with result_col1:
        if is_fraud:
            st.markdown('<div class="result-fraud">⚠️ FRAUDULENT TRANSACTION</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="result-legit">✅ LEGITIMATE TRANSACTION</div>', unsafe_allow_html=True)

    with result_col2:
        fraud_pct = probability[1] * 100
        st.metric("Fraud Probability", f"{fraud_pct:.2f}%",
                  delta=f"{'HIGH RISK' if fraud_pct > 50 else 'LOW RISK'}",
                  delta_color="inverse" if fraud_pct > 50 else "normal")

    with result_col3:
        legit_pct = probability[0] * 100
        st.metric("Legit Probability", f"{legit_pct:.2f}%")

    st.markdown("---")

    # Feature breakdown
    with st.expander("📋 Input Features Breakdown", expanded=False):
        display_data = input_data.copy()
        if has_scaled_amount:
            display_data['raw_amount'] = amount_input
        feature_df = pd.DataFrame.from_dict(display_data, orient='index', columns=['Value'])
        st.dataframe(feature_df, use_container_width=True)

# --- Footer ---
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #888; font-size: 0.9rem;'>
    Credit Card Fraud Detection System — ML InnovateX Hackathon<br>
    Built with Streamlit • Model: Logistic Regression • Dataset: Kaggle Credit Card Fraud
</div>
""", unsafe_allow_html=True)
