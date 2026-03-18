# Telco Customer Churn Prediction

A machine learning project that analyzes and predicts customer churn for a telecommunications company using the IBM [Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) from Kaggle.

## Overview

Customer churn occurs when customers stop using a service and is a critical business issue in the telecommunications industry. This project builds a customer churn prediction model by performing exploratory data analysis (EDA) and training several classifiers to identify customers most likely to churn.

## Dataset

The project uses the [Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) from Kaggle (IBM sample dataset).

- **Size:** 7,043 rows x 21 columns
- **Target variable:** `Churn` (Yes / No)
- **Class distribution:** ~73.5% No churn, ~26.5% Churn (imbalanced)

### Key Features

| Feature | Type | Description |
|---|---|---|
| `tenure` | Numeric | Number of months the customer has been with the company |
| `MonthlyCharges` | Numeric | Monthly subscription cost |
| `TotalCharges` | Numeric | Total amount charged (originally stored as string) |
| `Contract` | Categorical | Month-to-month, One year, Two year |
| `InternetService` | Categorical | DSL, Fiber optic, No |
| `PaymentMethod` | Categorical | Electronic check, Mailed check, Bank transfer, Credit card |

## Project Structure

```
customer-churn/
├── customer-churn.ipynb   # Main notebook with EDA and modelling
├── img/                   # Saved plots
│   ├── distribution_churn.png
│   ├── histogram_churn_distribution.png
│   ├── churn_distribution_contract_internet_payment.png
│   ├── correlation_heatmap.png
│   ├── feature_importances_xgboost.png
│   └── roc_auc_comparison.png
└── README.md
```

## Notebook Walkthrough

### 1. Data Loading

- Loaded the dataset with `pandas`.
- `TotalCharges` is stored as a string in the raw data and converted to `float64`.
- 11 missing values in `TotalCharges` (customers with 0 tenure) are handled during preprocessing.

### 2. Exploratory Data Analysis (EDA)

Key findings from the EDA:

- **Churn rate:** 26.5% overall.
- **Tenure:** Short-tenure customers churn at a much higher rate; long-term customers are more loyal.
- **Monthly charges:** High-paying customers are more likely to churn.
- **Contract type:** Month-to-month contracts have a 42.7% churn rate vs. 2.8% for two-year contracts.
- **Internet service:** Fiber optic customers churn at 41.9% vs. 7.4% for customers with no internet service.
- **Payment method:** Electronic check users churn at 45.3%, significantly higher than other methods.

### 3. Preprocessing

- Missing values in `TotalCharges` filled with the median.
- Binary and multi-class categorical columns encoded.
- Features scaled where required by the model.
- Dataset split into training and test sets (80/20).

### 4. Modelling

Multiple classifiers were evaluated, with model performance compared via ROC-AUC:

| Model | CV AUC | Test AUC | Accuracy | Churn Recall | Churn F1 |
|---|---|---|---|---|---|
| Logistic Regression | 0.8480 | 0.832 | 0.73 | 0.79 | 0.61 |
| Random Forest | 0.8491 | 0.832 | 0.75 | 0.71 | 0.60 |
| **XGBoost** | **0.8524** | **0.836** | 0.73 | **0.81** | **0.61** |

**XGBoost** was selected as the final model based on highest AUC and best churn Recall.

Because the dataset is imbalanced (3:1 ratio), evaluation focuses on **recall** and **F1-score** in addition to accuracy.

### 5. Feature Importance

XGBoost feature importances highlight the most predictive variables (see `img/feature_importances_xgboost.png`). Top contributing features generally include `tenure`, `MonthlyCharges`, `Contract`, and `InternetService`.

## Business Recommendations
 
Based on model findings, the highest-risk customer segments to target for retention are:
 
- Customers on **month-to-month contracts** → offer incentives to switch to annual or two-year plans
- **Fiber optic** subscribers → investigate whether pricing or service quality is driving dissatisfaction
- Customers paying by **electronic check** → encourage a switch to automatic payment methods
- Customers in their **first 12 months** of tenure → the critical early churn window

## Requirements

The notebook runs on [Kaggle](https://www.kaggle.com) (Python 3.12). Key dependencies:

- `pandas`
- `matplotlib`
- `seaborn`
- `scikit-learn`
- `xgboost`

## How to Run
 
1. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
2. Place the CSV in the same directory as the notebook
3. Install dependencies: `pip install pandas numpy matplotlib seaborn scikit-learn xgboost`
4. Run all cells in `customer-churn.ipynb`