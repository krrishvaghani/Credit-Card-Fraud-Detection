# 🔍 Credit Card Fraud Detection System

> **ML InnovateX Hackathon** — End-to-End Machine Learning Pipeline for Real-Time Fraud Detection

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](YOUR_STREAMLIT_URL_HERE)
![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-red.svg)

---

## 📌 Project Overview

This project implements a **complete machine learning pipeline** to detect fraudulent credit card transactions. It addresses the challenge of extreme class imbalance (fraud represents only ~0.17% of transactions) through advanced resampling techniques and careful model selection.

### Key Features
- **Exploratory Data Analysis (EDA)** — Comprehensive visualization and statistical analysis
- **Data Preprocessing** — Feature scaling, missing value handling, SMOTE oversampling
- **Feature Selection** — Random Forest-based feature importance ranking (top 15 features)
- **4 ML Models** — Logistic Regression, Decision Tree, Random Forest, Gradient Boosting
- **Deep Learning** — Artificial Neural Network (ANN) with Keras/TensorFlow
- **Hyperparameter Tuning** — RandomizedSearchCV for Random Forest optimization
- **SHAP Explainability** — Model interpretation using SHAP values
- **Streamlit Deployment** — Interactive web app for real-time predictions

---

## 📊 Model Performance Comparison

| Model | ROC-AUC | Handles Imbalance | Recommended |
|-------|---------|-------------------|-------------|
| **ANN (Keras)** | **0.9950** | ✅ Yes | ✅ Best Overall |
| Logistic Regression | 0.9736 | ✅ Yes | ✅ Runner-up (Deployed) |
| Decision Tree | 0.5000 | ⚠️ Partial | ❌ |
| Gradient Boosting | 0.5000 | ❌ No | ❌ |
| Random Forest (Tuned) | 0.4887 | ✅ Yes | ❌ |

> **Deployment Choice**: Logistic Regression was selected for deployment due to its lightweight nature, fast inference time, and strong ROC-AUC (0.9736), making it ideal for real-time production use.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────┐
│             DATA PIPELINE                        │
│                                                  │
│  creditcard.csv → EDA → Preprocessing → SMOTE   │
│       ↓                                          │
│  Feature Selection (Top 15 by RF importance)     │
│       ↓                                          │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐        │
│  │   LR     │ │   DT     │ │   RF     │  ...   │
│  └──────────┘ └──────────┘ └──────────┘        │
│       ↓                                          │
│  Model Comparison → Best Model Selection         │
│       ↓                                          │
│  Export (.pkl) → Streamlit App (app.py)          │
└─────────────────────────────────────────────────┘
```

---

## 🔬 Overfitting Analysis

| Model | Train ROC-AUC | Test ROC-AUC | Gap | Status |
|-------|--------------|-------------|-----|--------|
| Logistic Regression | 1.0000 | 0.9736 | 0.0264 | ✅ OK |
| ANN | 1.0000 | 0.9950 | 0.0050 | ✅ OK |
| Decision Tree | 1.0000 | 0.5000 | 0.5000 | ⚠️ Overfit |
| Random Forest | 1.0000 | 0.4887 | 0.5113 | ⚠️ Overfit |
| Gradient Boosting | 1.0000 | 0.5000 | 0.5000 | ⚠️ Overfit |

**Key Observations:**
- **Logistic Regression** with balanced class weights and regularization (C=0.1) demonstrates strong generalization with minimal overfitting (gap = 0.03).
- **ANN** achieves the best test ROC-AUC (0.995) with BatchNormalization and Dropout layers preventing overfitting.
- **Tree-based models** (DT, RF, GB) severely overfit to the training data, likely due to the small dataset size and extreme class imbalance.
- **SMOTE** effectively balances the training set but cannot compensate for having very few fraud samples in the test set.

---

## 📁 Repository Structure

```
├── app.py                          # Streamlit web application
├── requirements.txt                # Python dependencies
├── fraud_model_lr.pkl              # Trained Logistic Regression model
├── scaler.pkl                      # Fitted StandardScaler
├── features.json                   # Selected feature names
├── config.json                     # Model configuration
├── ML_InnovateX_Hackathon.ipynb    # Complete analysis notebook
├── README.md                       # This file
└── .gitignore                      # Git ignore rules
```

---

## 🚀 How to Run

### Option 1: Streamlit Cloud (Live Demo)
👉 [Click here to try the app](YOUR_STREAMLIT_URL_HERE)

### Option 2: Run Locally
```bash
# Clone the repository
git clone https://github.com/krrishvaghani/Credit-Card-Fraud-Detection.git
cd credit-card-fraud-detection

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

### Option 3: Run the Notebook
```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn tensorflow shap joblib
jupyter notebook ML_InnovateX_Hackathon.ipynb
```

---

## 📦 Dataset

- **Source**: [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Features**: 28 PCA-transformed features (V1-V28), Time, Amount
- **Target**: Class (0 = Legitimate, 1 = Fraud)
- **Imbalance Ratio**: ~99.83% legitimate vs ~0.17% fraud

---

## 🛠️ Technologies Used

- **Python 3.10+**
- **Pandas** & **NumPy** — Data manipulation
- **Matplotlib** & **Seaborn** — Visualization
- **Scikit-learn** — ML models, preprocessing, evaluation
- **Imbalanced-learn** — SMOTE oversampling
- **TensorFlow/Keras** — Artificial Neural Network
- **SHAP** — Model explainability
- **Streamlit** — Web application deployment

---

## 👨‍💻 Author

ML InnovateX Hackathon Participant

---

## 📜 License

This project is for educational and hackathon purposes.
