# Breast Cancer Classification — ML Assignment 2

#### Owner: Raghuvaran Mohanavel
#### BITS ID : 2025AC05143

**Course:** M.Tech (AIML/DSE) — Machine Learning
**Institution:** BITS Pilani, WILP

---

## a. Problem Statement

Breast cancer diagnosis relies on correctly classifying a tumor as **malignant**
or **benign** based on measurements taken from digitized images of a fine
needle aspirate (FNA) of a breast mass. This project builds and compares six
supervised classification models that predict tumor malignancy from
cell-nuclei measurements, and exposes them through an interactive Streamlit
web application so predictions and evaluation metrics can be explored on
demand.

---

## b. Dataset Description

- **Name:** Breast Cancer Wisconsin (Diagnostic) Data Set
- **Source:** UCI Machine Learning Repository
  (https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic),
  also available via `sklearn.datasets.load_breast_cancer`
- **Instances:** 569 (≥ 500 required ✅)
- **Features:** 30 numeric features (≥ 12 required ✅) — mean, standard error,
  and "worst" (largest) values of 10 real-valued measurements computed for
  each cell nucleus (radius, texture, perimeter, area, smoothness,
  compactness, concavity, concave points, symmetry, fractal dimension)
- **Target:** Binary — `0 = malignant`, `1 = benign`
- **Class balance:** 212 malignant / 357 benign
- **Missing values:** None

**Train/test split:** 80% train (455 rows) / 20% test (114 rows), stratified
on the target, `random_state=42`. Features were standardized with
`StandardScaler` fit on the training split only. The held-out test split is
saved as `test_data.csv` and is the file to upload in the Streamlit app.

---

## c. GitHub Repository Link

https://github.com/2025ac05143/breast_cancer_classification

---

## d. Models Used

The 5 models mandated by the assignment brief (Logistic Regression, Decision
Tree, kNN, Naive Bayes, Random Forest) were trained in
[`model/train_models.ipynb`](model/train_models.ipynb), which covers:

- **Data loading** from `sklearn.datasets.load_breast_cancer`
- **EDA** — class distribution, `.describe()` summary, missing-value check,
  IQR-based outlier detection with boxplots, and a feature correlation heatmap
- **Preprocessing** — median imputation (safety net; no missing values exist
  in this dataset), `StandardScaler` feature scaling, 80/20 stratified
  train/test split
- **Hyperparameter tuning** — `GridSearchCV` with 5-fold stratified
  cross-validation (scoring = F1) for every model
- **Final evaluation** on the held-out test set

A plain script version, [`model/train_models.py`](model/train_models.py), is
also included with the same core training logic (no EDA/tuning) for quick
reruns.

*(Note: the assignment brief's overview text says "6 ML models" but the
numbered list under Step 2 names only 5 — this submission implements all 5
named models.)*

### Comparison Table (metrics computed on the 114-row held-out test set, using the tuned models)

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.9737 | 0.9957 | 0.9726 | 0.9861 | 0.9793 | 0.9433 |
| kNN | 0.9649 | 0.9714 | 0.9595 | 0.9861 | 0.9726 | 0.9245 |
| Random Forest (Ensemble) | 0.9561 | 0.9924 | 0.9589 | 0.9722 | 0.9655 | 0.9054 |
| Naive Bayes (Gaussian) | 0.9298 | 0.9868 | 0.9444 | 0.9444 | 0.9444 | 0.8492 |
| Decision Tree | 0.9035 | 0.9358 | 0.9420 | 0.9028 | 0.9220 | 0.7969 |

### Observations

| ML Model Name | Observation about model performance |
|---|---|
| Logistic Regression | Best overall performer even after tuning (`GridSearchCV` selected a moderately regularized `C`). The classes are close to linearly separable once features are standardized, so a linear decision boundary generalizes very well — highest accuracy, F1, and MCC of all 5 models. |
| Decision Tree | Weakest performer, even after tuning `max_depth`, `min_samples_split/leaf`, and `criterion`. A single tree still overfits relative to ensembles and margin-based methods, giving the lowest AUC (0.9358) and MCC (0.7969). |
| kNN | Strong performer after tuning `n_neighbors`, `weights`, and `distance metric` — second-best F1. Distance-based classification works well because standardized features put all measurements on a comparable scale. |
| Naive Bayes (Gaussian) | Mid-tier even after tuning `var_smoothing`. The independence assumption between features is clearly violated here (e.g. radius, perimeter, and area are highly correlated per the EDA correlation heatmap), which caps precision/recall despite a strong AUC. |
| Random Forest (Ensemble) | Strong, stable performer after tuning `n_estimators`, `max_depth`, `min_samples_split`, and `max_features`. Averaging many trees fixes the overfitting seen in the single Decision Tree, with the second-highest AUC (0.9924). |
| **Overall Winner for this dataset** | **Logistic Regression** — highest accuracy (0.9737), AUC (0.9957), F1 (0.9793), and MCC (0.9433) even after all models were hyperparameter-tuned. This suggests the malignant/benign classes are well-separated by a linear combination of the 30 standardized features, so the extra complexity of tree-based or non-parametric models isn't needed to get the best result here. |

---

## Repository Structure

```
project-folder/
│-- app.py                      # Streamlit application
│-- requirements.txt            # Python dependencies
│-- README.md                   # This file
│-- test_data.csv               # Held-out test split (114 rows, 30 features + target)
│-- .streamlit/
│   └-- config.toml             # Red & white minimal theme for the app
│-- model/
│   │-- train_models.ipynb      # EDA + preprocessing + hyperparameter tuning + training (primary)
│   │-- train_models.py         # Plain-script version (no EDA/tuning) for quick reruns
│   │-- logistic_regression.pkl
│   │-- decision_tree.pkl
│   │-- knn.pkl
│   │-- naive_bayes.pkl
│   │-- random_forest.pkl
│   │-- scaler.pkl              # StandardScaler fit on training data
│   └-- imputer.pkl             # SimpleImputer (median) fit on training data
```

## How to Run Locally

```bash
pip install -r requirements.txt

# Option A: run the full notebook (EDA + tuning + training)
jupyter nbconvert --to notebook --execute --inplace model/train_models.ipynb

# Option B: quick script version (no EDA/tuning, fixed hyperparameters)
python model/train_models.py

streamlit run app.py
```

## Live App

`<< PASTE YOUR STREAMLIT COMMUNITY CLOUD APP URL HERE BEFORE SUBMITTING >>`

## App Features

1. **Sidebar controls** — upload `test_data.csv` (or any CSV with the same 30
   feature columns + `target` column), choose any of the 5 trained models,
   and toggle a side-by-side comparison across all models, all from one
   panel on the left
2. **Evaluation metrics display** — Accuracy, AUC, Precision, Recall, F1, MCC
   shown live for the selected model, plus an optional comparison table
   across all models on the uploaded data
3. **Confusion matrix & classification report** — visual confusion matrix
   heatmap and a full per-class classification report table
4. **Minimal red & white theme** — clean, sidebar-first layout with
   consistent heading sizes for readability
