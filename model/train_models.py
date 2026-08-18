"""
train_models.py
----------------
Trains 5 classification models (Logistic Regression, Decision Tree, kNN,
Naive Bayes, Random Forest) on the Breast Cancer Wisconsin (Diagnostic)
dataset and saves the fitted models + scaler + test split to disk so the
Streamlit app can load them without retraining.

Dataset: Breast Cancer Wisconsin (Diagnostic)
Source : UCI ML Repository / scikit-learn built-in loader
         (https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)
Task   : Binary classification (malignant vs benign)
Shape  : 569 instances x 30 features
"""

import os
import joblib
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier

# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="target")  # 0 = malignant, 1 = benign

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------------------------------------------------------------------------
# 2. Scale features
# ---------------------------------------------------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# ---------------------------------------------------------------------------
# 3. Train all 5 models
# ---------------------------------------------------------------------------
models = {
    "logistic_regression": LogisticRegression(max_iter=5000, random_state=42),
    "decision_tree": DecisionTreeClassifier(random_state=42),
    "knn": KNeighborsClassifier(n_neighbors=5),
    "naive_bayes": GaussianNB(),
    "random_forest": RandomForestClassifier(n_estimators=200, random_state=42),
}

os.makedirs(os.path.dirname(__file__), exist_ok=True)

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    joblib.dump(model, os.path.join(os.path.dirname(__file__), f"{name}.pkl"))
    print(f"Saved model: {name}")

# ---------------------------------------------------------------------------
# 4. Save scaler
# ---------------------------------------------------------------------------
joblib.dump(scaler, os.path.join(os.path.dirname(__file__), "scaler.pkl"))
print("Saved scaler.pkl")

# ---------------------------------------------------------------------------
# 5. Save test data (unscaled, with target column) for the Streamlit app
#    This is the file to be uploaded as "test_data.csv" in the app.
# ---------------------------------------------------------------------------
test_df = X_test.copy()
test_df["target"] = y_test.values
test_csv_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "test_data.csv")
test_df.to_csv(test_csv_path, index=False)
print(f"Saved test data: {test_csv_path} (shape={test_df.shape})")

print("\nAll models trained and saved successfully.")
