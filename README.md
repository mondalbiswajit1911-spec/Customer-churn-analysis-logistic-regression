# Customer Churn Analysis using Logistic Regression

A complete, reproducible, beginner-friendly machine learning project analyzing telecom customer churn using **Logistic Regression** as the primary interpretable model, benchmarked against **Decision Tree**, **Random Forest**, and **Gradient Boosting** classifiers.

---

## Project Overview

Acquiring a new telecom customer costs significantly more than retaining an existing one. This project builds a leak-free binary classification pipeline to predict which customers are likely to churn (`Churn = Yes`) , interprets the key churn drivers using **Logistic Regression odds ratios**, and optimizes the decision threshold to catch more at-risk customers for targeted retention campaigns.

## Problem Statement

Given customer demographics, subscribed phone/internet services, contract details, and billing information, predict whether a telecom subscriber will **churn (`Yes` = 1)** or **stay (`No` = 0)** — and quantify which factors most strongly drive churn risk.

## Objectives

1. Merge and validate the three relational telecom dataset files (`churn_data.csv`, `customer_data.csv`, `internet_data.csv`) using `customerID`.
2. Perform thorough Exploratory Data Analysis (EDA) covering missing values, duplicates, outliers, class imbalance, feature distributions, and correlations.
3. Build a strictly **leak-free preprocessing pipeline** using `scikit-learn` `ColumnTransformer` and `Pipeline` (fitted only on training data).
4. Train, tune, and interpret **Logistic Regression** models (baseline,  class-weighted, and `GridSearchCV`-tuned) including **VIF multicollinearity checks**, **odds ratios**, and **out-of-fold probability threshold optimization**.
5. Benchmark Logistic Regression fairly against **Decision Tree**, **Random Forest**, and **Gradient Boosting**.
6. Provide actionable business recommendations to reduce customer churn.

---

## Dataset Description

The dataset consists of **7,043 unique customers** and **21 variables**, split across three CSV files sharing the unique key `customerID` (plus a data dictionary):

| File | Shape | Contents |
| :--- | :---: | :--- |
| `churn_data.csv` | 7,043 × 9 | `customerID`, `tenure`, `PhoneService`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges`, `Churn` |
| `customer_data.csv` | 7,043 × 5 | `customerID`, `gender`, `SeniorCitizen`, `Partner`, `Dependents` |
| `internet_data.csv` | 7,043 × 9 | `customerID`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` |
| `Telecom_Churn_Data_Dictionary.csv` | 21 rows | Variable names and descriptions (loaded with `encoding="latin1"` to handle non-breaking spaces) |

- **Target Variable (`Churn`):**
  - `No` (Retained): **5,174 customers (73.46%)**
  - `Yes` (Churned): **1,869 customers (26.54%)**
  - Class imbalance ratio ≈ **2.77 : 1**
- **Data Quality Finding:** Zero duplicate rows; **11 blank entries** in `TotalCharges`, all belonging to customers with **`tenure == 0`** (`Churn == 'No'`). These were filled with `0.0`.
- **Outliers:** Zero IQR outliers in `tenure`, `MonthlyCharges`, or `TotalCharges`.

---

## Technologies & Libraries Used

- **Python 3.14**
- `pandas` (3.0.3) & `numpy` (2.5.1) — data manipulation & numerical computing
- `matplotlib` (3.11.1) & `seaborn` (0.13.2) — visualizations
- `scikit-learn` (1.9.0) — preprocessing pipelines, cross-validation, `GridSearchCV`, classification models & metrics
- `statsmodels` (0.15.0) — Variance Inflation Factor (VIF) multicollinearity diagnostics
- `jupyter` / `nbformat` / `nbclient` — notebook development and automated execution

---

## Project Workflow

1. **Project Introduction** — Problem framing, objectives, dataset overview.
2. **Library Imports & Reproducibility** — Fixed `RANDOM_STATE = 42`.
3. **Data Loading & Merging** — Verified 1-to-1 join on `customerID` across all three CSVs (final shape `7,043 × 21`).
4. **Exploratory Data Analysis (EDA)** — Summary stats, hidden missing values check, churn distribution, numerical histograms/boxplots, IQR outlier test, churn rate across all categorical features, and correlation heatmap.
5. **Data Preprocessing** — Dropped `customerID`, imputed `TotalCharges = 0.0` where `tenure == 0`, consolidated redundant `'No internet service'` / `'No phone service'` labels into `'No'`, and avoided perfect multicollinearity by excluding the exact linear sum `num_services` from the modeling feature matrix.
6. **Stratified Train/Test Split & VIF Check** — 80/20 stratified split (`5,634` train / `1,409` test, both preserving **26.54%** churn rate). `StandardScaler` + `OneHotEncoder(drop='first')` wrapped inside `ColumnTransformer`.
7. **Model Development** — Trained 6 models with 5-fold `StratifiedKFold` CV; tuned Logistic Regression with `GridSearchCV` optimizing ROC-AUC.
8. **Model Evaluation** — Accuracy, Precision, Recall, F1-score, ROC-AUC, PR-AUC, Confusion Matrix, Classification Report, and **out-of-fold threshold tuning**.
9. **Visualization & Interpretation** — ROC curves, Precision-Recall curves, model comparison bar chart, and Logistic Regression coefficients / odds ratios.
10. **Conclusions & Business Recommendations** — Actionable retention insights, limitations, and future work.

---

## Algorithms Implemented

1. **Logistic Regression (Baseline)** — L2-regularized default (`C=1.0`, `solver='lbfgs'`)
2. **Logistic Regression (Balanced)** — `class_weight='balanced'` to up-weight minority churners
3. **Logistic Regression (Tuned)** — `GridSearchCV` over `C`, `solver` (`lbfgs`/`liblinear`), and `class_weight` (Best: `C=10.0`, `class_weight=None`, `solver='liblinear'`, CV ROC-AUC = `0.8464`)
4. **Decision Tree (Balanced)** — Depth-constrained tree (`max_depth=5`, `min_samples_leaf=20`)
5. **Random Forest (Balanced)** — 300 regularized trees (`max_depth=10`, `min_samples_leaf=10`)
6. **Gradient Boosting** — 150 sequential trees (`learning_rate=0.05`, `max_depth=3`)

---

## Key Results & Findings

### Model Performance Comparison (Test Set, `n = 1,409`, Default Threshold = `0.50`)

| Model | CV ROC-AUC | Test Accuracy | Precision | Recall | F1-Score | Test ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Balanced)** | 0.8469 | 0.7566 | 0.5275 | 0.7941 | **0.6339** | **0.8458** | 0.6541 |
| **Gradient Boosting** | **0.8487** | 0.8020 | **0.6644** | 0.5134 | 0.5792 | 0.8455 | **0.6618** |
| **Logistic Regression (Baseline)** | 0.8460 | **0.8055** | 0.6582 | 0.5561 | 0.6029 | 0.8422 | 0.6351 |
| **Logistic Regression (Balanced)** | 0.8459 | 0.7402 | 0.5069 | 0.7861 | 0.6164 | 0.8419 | 0.6341 |
| **Logistic Regression (Tuned)** | 0.8464 | **0.8055** | 0.6572 | 0.5588 | 0.6040 | 0.8418 | 0.6297 |
| **Decision Tree (Balanced)** | 0.8250 | 0.7303 | 0.4951 | **0.8075** | 0.6138 | 0.8297 | 0.6008 |

### Threshold Optimization (Tuned Logistic Regression, Selected on Training OOF Only)

| Configuration | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Tuned LR (`t = 0.500`, default) | **0.8055** | **0.6572** | 0.5588 | 0.6040 | 0.8418 |
| **Tuned LR (`t = 0.335`, OOF F1-optimal)** | 0.7630 | 0.5402 | **0.7193** | **0.6170** | 0.8418 |

Lowering the threshold from `0.500` to `0.335` (chosen strictly from 5-fold out-of-fold training probabilities) boosts **Recall** on churners by **+16.05 percentage points** (`55.88% → 71.93%`) and increases **F1-score** (`0.6040 → 0.6170`).

### Top Churn Risk Drivers & Retention Factors (Tuned Logistic Regression Odds Ratios)

- **Increases Churn Risk (`OR > 1`):**
  - `InternetService_Fiber optic`: coef `+1.9804` (**OR = 7.25**)
  - `StreamingMovies_Yes`: coef `+0.6922` (**OR = 2.00**)
  - `StreamingTV_Yes`: coef `+0.6919` (**OR = 2.00**)
  - `TotalCharges` (standardized): coef `+0.5773` (**OR = 1.78**)
  - `MultipleLines_Yes`: coef `+0.5218` (**OR = 1.69**)
  - `PaymentMethod_Electronic check`: coef `+0.3811` (**OR = 1.46**)
  - `PaperlessBilling_Yes`: coef `+0.3697` (**OR = 1.45**)
  - `SeniorCitizen`: coef `+0.1448` (**OR = 1.16**)
- **Reduces Churn Risk (`OR < 1`):**
  - `InternetService_No`: coef `-2.0002` (**OR = 0.14**)
  - `Contract_Two year`: coef `-1.3695` (**OR = 0.25**)
  - `tenure` (standardized): coef `-1.2977` (**OR = 0.27**)
  - `Contract_One year`: coef `-0.6990` (**OR = 0.50**)
  - `Dependents_Yes`: coef `-0.2250` (**OR = 0.80**)
  - `OnlineSecurity_Yes`: coef `-0.1906` (**OR = 0.83**)
  - `TechSupport_Yes`: coef `-0.1387` (**OR = 0.87**)

> **Note on Multicollinearity:** Because `MonthlyCharges` is nearly a linear combination of `InternetService` and add-on services (residual VIF = `861.9`), its multivariate coefficient reflects pricing adjustment *holding service choices constant* (`-1.4345`, OR = `0.24`), whereas its marginal relationship in EDA is positively associated with churn.

### Key Business Recommendations

1. **Migrate Month-to-month customers** to 1-year or 2-year contracts with targeted loyalty incentives.
2. **Prioritize onboarding in the first 12 months**, where churn is heavily concentrated.
3. **Review Fiber optic pricing and service reliability**, which shows the highest churn odds.
4. **Encourage auto-pay adoption** among Electronic check users via small billing credits.
5. **Bundle `OnlineSecurity` and `TechSupport`**, both associated with lower churn risk.

---

## Installation Instructions

1. Clone or download this repository and navigate to the project directory.
2. Install the required Python libraries:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn statsmodels jupyter ipykernel
```

## How to Run the Notebook

Make sure the dataset files (`churn_data.csv`, `customer_data.csv`, `internet_data.csv`, and `Telecom_Churn_Data_Dictionary.csv`) are in the **same folder** as the notebook.

- **Interactive mode (Jupyter Lab / Notebook):**
  ```bash
  jupyter notebook Customer_Churn_Analysis_Logistic_Regression.ipynb
  ```
- **Headless automated execution:**
  ```bash
  jupyter nbconvert --to notebook --execute --inplace Customer_Churn_Analysis_Logistic_Regression.ipynb
  ```

---

## Repository Structure

```text
├── Customer_Churn_Analysis_Logistic_Regression.ipynb   # Complete executed ML notebook (48 cells)
├── README.md                                           # Project documentation & actual results
├── churn_data.csv                                      # Provided dataset: contract, billing & target
├── customer_data.csv                                   # Provided dataset: customer demographics
├── internet_data.csv                                   # Provided dataset: internet & add-on services
└── Telecom_Churn_Data_Dictionary.csv                   # Provided data dictionary
```

---

## Limitations & Future Improvements

- **Static Snapshot:** No longitudinal usage trends (e.g., support ticket volume, dropped calls, or billing disputes).
- **Cost-Blind Threshold:** Optimizing F1 assumes equal-ish trade-offs; incorporating **customer lifetime value (CLV)** and **retention offer cost** would enable direct profit maximization.
- **Future Enhancements:**
  - Add domain interaction terms (e.g., `tenure × Contract`, `InternetService × TechSupport`).
  - Explore calibrated XGBoost / LightGBM with SHAP interpretability alongside Logistic Regression.
  - Deploy the scikit-learn `Pipeline` behind a lightweight FastAPI or Streamlit scoring app.
