"""
app.py
------
Streamlit app to demonstrate 5 classification models trained on the
Breast Cancer Wisconsin (Diagnostic) dataset.

Run locally:
    streamlit run app.py

Features:
    a. Upload test CSV (must match schema of test_data.csv)
    b. Select a model from a dropdown
    c. View evaluation metrics (Accuracy, AUC, Precision, Recall, F1, MCC)
    d. View confusion matrix + classification report
"""

import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score, recall_score,
    f1_score, matthews_corrcoef, confusion_matrix, classification_report
)

st.set_page_config(page_title="Breast Cancer Classifier Demo", layout="wide")

st.markdown(
    """
    <style>
    h1 { font-size: 1.9rem !important; font-weight: 700; }
    h2 { font-size: 1.3rem !important; font-weight: 600; }
    h3 { font-size: 1.05rem !important; font-weight: 600; }
    [data-testid="stSidebar"] { background-color: #FFF1F1; }
    [data-testid="stMetricValue"] { color: #DC2626; }
    [data-testid="stMetricLabel"] { font-weight: 500; }
    </style>
    """,
    unsafe_allow_html=True,
)

MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.pkl",
    "Decision Tree": "decision_tree.pkl",
    "K-Nearest Neighbors": "knn.pkl",
    "Naive Bayes (Gaussian)": "naive_bayes.pkl",
    "Random Forest (Ensemble)": "random_forest.pkl",
}

FEATURE_COLUMNS = [
    'mean radius', 'mean texture', 'mean perimeter', 'mean area',
    'mean smoothness', 'mean compactness', 'mean concavity',
    'mean concave points', 'mean symmetry', 'mean fractal dimension',
    'radius error', 'texture error', 'perimeter error', 'area error',
    'smoothness error', 'compactness error', 'concavity error',
    'concave points error', 'symmetry error', 'fractal dimension error',
    'worst radius', 'worst texture', 'worst perimeter', 'worst area',
    'worst smoothness', 'worst compactness', 'worst concavity',
    'worst concave points', 'worst symmetry', 'worst fractal dimension'
]

TARGET_NAMES = ["malignant", "benign"]


@st.cache_resource
def load_scaler():
    return joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))


@st.cache_resource
def load_model(filename):
    return joblib.load(os.path.join(MODEL_DIR, filename))


def compute_metrics(y_true, y_pred, y_prob):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "AUC": roc_auc_score(y_true, y_prob),
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1 Score": f1_score(y_true, y_pred),
        "MCC": matthews_corrcoef(y_true, y_pred),
    }


st.title("⚕️Breast Cancer Classification Application")
st.markdown(
    """
This app demonstrates **5 classification models** trained on the
[Breast Cancer Wisconsin (Diagnostic) dataset](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)
(569 instances, 30 features, binary classification: *malignant* vs *benign*) and lets you:

- 🔍 **Explore** the uploaded test dataset
- 📊 **Upload** your own test data (CSV)
- 🧮 **Compare** all 5 trained ML models side by side
- 🧩 **Classify** samples and review metrics, confusion matrix & classification report

Use the **sidebar** to upload data, choose a model, and toggle model comparison.
"""
)

st.markdown(
    """
    <div style="background-color:#FFF1F1;border-left:4px solid #DC2626;
                padding:0.75rem 1rem;border-radius:6px;margin-top:0.5rem;">
    📁 <b>Dataset:</b> Breast Cancer Wisconsin (Diagnostic) &mdash; 569 instances, 30 features &nbsp;|&nbsp;
    <a href="https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic" target="_blank">View source (UCI)</a>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Sidebar: dataset upload, model selection, comparison toggle --------
st.sidebar.markdown("**🗄️ Data & Model Configuration**")
uploaded_file = st.sidebar.file_uploader(
    "**📊 Upload test data**",
    type=["csv"]
)
st.sidebar.warning("**Test data must contain the 30 feature columns and 'target' column**")
# st.sidebar.markdown("---")
model_choice = st.sidebar.selectbox("**🎛️ Choose a classification model**", list(MODEL_FILES.keys()))
compare_all = st.sidebar.checkbox("Compare against all 5 models")

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    missing_cols = [c for c in FEATURE_COLUMNS + ["target"] if c not in df.columns]
    if missing_cols:
        st.error(f"Uploaded file is missing required columns: {missing_cols}")
        st.stop()

    st.success(f"Loaded {df.shape[0]} rows × {df.shape[1]} columns")
    with st.expander("Preview uploaded data"):
        st.dataframe(df.head())

    X = df[FEATURE_COLUMNS]
    y_true = df["target"]

    scaler = load_scaler()
    X_scaled = scaler.transform(X)

    model = load_model(MODEL_FILES[model_choice])

    y_pred = model.predict(X_scaled)
    y_prob = model.predict_proba(X_scaled)[:, 1]

    # --- Evaluation metrics ---------------------------------------------
    st.header("📊 Evaluation Metrics")
    metrics = compute_metrics(y_true, y_pred, y_prob)
    metric_cols = st.columns(6)
    for col, (name, value) in zip(metric_cols, metrics.items()):
        col.metric(name, f"{value:.4f}")

    if compare_all:
        st.subheader("Comparison across all models")
        rows = []
        for name, fname in MODEL_FILES.items():
            m = load_model(fname)
            p = m.predict(X_scaled)
            prob = m.predict_proba(X_scaled)[:, 1]
            row = {"Model": name}
            row.update(compute_metrics(y_true, p, prob))
            rows.append(row)
        comp_df = pd.DataFrame(rows).sort_values("F1 Score", ascending=False)
        st.dataframe(comp_df.style.format({c: "{:.4f}" for c in comp_df.columns if c != "Model"}))
    st.markdown("---")
    # --- Confusion matrix / classification report ------------------------
    st.header("🎛️ Confusion Matrix & Classification Report")
    c1, c2 = st.columns(2)

    with c1:
        cm = confusion_matrix(y_true, y_pred)
        fig, ax = plt.subplots(figsize=(4, 3.5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Reds",
                    xticklabels=TARGET_NAMES, yticklabels=TARGET_NAMES, ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"Confusion Matrix — {model_choice}")
        st.pyplot(fig)

    with c2:
        report = classification_report(y_true, y_pred, target_names=TARGET_NAMES, output_dict=True)
        report_df = pd.DataFrame(report).transpose()
        st.dataframe(report_df.style.format("{:.3f}"))

else:
    st.info("👆 Upload the `test_data.csv` file (included in this repository) to get started.")

st.markdown("---")
st.caption("Owner: Raghuvaran Mohanavel (2025AC05143)")
