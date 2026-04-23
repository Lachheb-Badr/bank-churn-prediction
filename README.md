# 🏦 Bank Customer Churn Prediction

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Pandas](https://img.shields.io/badge/Pandas-2.0-150458?style=flat&logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=flat&logo=jupyter&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-red)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-orange)


Customer churn is one of the most critical challenges in the banking industry. Retaining an existing customer is significantly less costly than acquiring a new one, making early churn detection a high-value business problem.

This project builds an end-to-end machine learning pipeline to predict whether a bank customer is likely to leave, based on demographic and financial data. Starting from a dataset of 10,000 customers, the pipeline covers data exploration, feature engineering, preprocessing, model training with hyperparameter tuning, and evaluation.

Three classification models were benchmarked — Logistic Regression, Random Forest, and XGBoost — with cross-validated F1 scoring used to select the best performer. The final model is served through an interactive **Streamlit** application that allows users to input a customer profile and instantly obtain a churn probability along with a risk assessment.

---


## 📊 Dataset

The dataset contains **10,000 bank customers** with the following features:

| Feature | Type | Description |
|---|---|---|
| `customer_id` | Identifier | Unique customer ID (dropped before training) |
| `credit_score` | Numerical | Customer's credit score (300–900) |
| `country` | Categorical | Country of residence (France, Germany, Spain) |
| `gender` | Categorical | Customer's gender |
| `age` | Numerical | Customer's age |
| `tenure` | Numerical | Number of years with the bank (0–10) |
| `balance` | Numerical | Account balance |
| `products_number` | Numerical | Number of bank products owned (1–4) |
| `credit_card` | Binary | Whether the customer has a credit card |
| `active_member` | Binary | Whether the customer is an active member |
| `estimated_salary` | Numerical | Estimated annual salary |
| `churn` | Binary | **Target** — 1 if the customer left, 0 otherwise |

The dataset is **imbalanced**: approximately 20% of customers churned and 80% stayed. This is handled by using `class_weight="balanced"` in applicable models and evaluating with F1 score rather than accuracy.

---

## 🔍 Key EDA Findings

- **Age** is the strongest individual predictor — most churners are between 40 and 60 years old.
- **Germany** shows a significantly higher churn rate than France and Spain.
- **Inactive members** churn at a much higher rate than active ones.
- **Female customers** churn slightly more than male customers.
- Numerical features show weak linear correlation with churn, suggesting non-linear models are better suited.

---


## 📈 Results

| Model | CV F1 Score |
|---|---|
| Logistic Regression | 0.5009 |
| Random Forest | 0.6285 |
| XGBoost | 0.5921 |

**Best model:** Random Forest

**Test set performance:**

| Metric | Class 0 (Stay) | Class 1 (Churn) |
|---|---|---|
| Precision | 0.91 | 0.59 |
| Recall | 0.88 | 0.67 |
| F1 Score | 0.90 | 0.63 |

---

## 🛠️ Technical Details

### Preprocessing pipeline

- **Numerical features** (`credit_score`, `age`, `tenure`, `balance`, `products_number`, `estimated_salary`): standardized with `StandardScaler`
- **Categorical features** (`country`, `gender`, `credit_card`, `active_member`): encoded with `OneHotEncoder(drop='first')`
- The preprocessor is embedded inside a `sklearn.Pipeline` to prevent data leakage

### Model selection

All models are tuned with `RandomizedSearchCV` using F1 as the scoring metric to account for class imbalance. The best model across all three candidates is automatically selected and persisted with `joblib`.

---

## 📓 Notebooks

The `notebooks/` folder follows the same structure as the `src/` modules and is intended for exploration and visualization:

| Notebook | Content |
|---|---|
| `01_data_inspection` | Loading, shape, missing values, duplicates |
| `02_feature_engineering` | Applying and validating engineering steps |
| `03_eda` | Distributions, churn rates, correlation heatmap |
| `04_preprocessing` | Transformer demo, saving processed data |
| `05_modeling` | Full training run, evaluation, feature importances |
