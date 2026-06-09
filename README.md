# Customer Churn Prediction | End-to-End ML Pipeline

A complete machine learning pipeline that predicts customer churn for a telecom company. Built as an end-to-end project covering data generation, exploratory analysis, feature engineering, and model comparison.

**Author:** Rudra Lakhani

---

## Business Problem

Customer churn -- when a customer stops using a company's service -- is one of the most expensive problems in the telecom industry.

- Acquiring a new customer costs **5-25x more** than retaining an existing one
- The average telecom churn rate is **20-30%** per year
- Early identification of at-risk customers allows targeted retention campaigns

This project builds a predictive model to identify customers likely to churn, enabling proactive intervention.

---

## Pipeline Architecture

```
+---------------------+     +-------------------+     +-----------------------+     +---------------------+
|  1. DATA GENERATION |     |  2. EDA           |     |  3. FEATURE           |     |  4. MODEL TRAINING  |
|                     | --> |                   | --> |     ENGINEERING        | --> |     & EVALUATION    |
|  generate_data.py   |     |  eda.py           |     |  feature_engineering  |     |  train_model.py     |
|  1200 customers     |     |  8 visualizations |     |  5 derived features   |     |  4 ML models        |
|  21 features        |     |  Statistical      |     |  One-hot encoding     |     |  SMOTE balancing    |
|  ~27% churn rate    |     |  analysis         |     |  Feature scaling      |     |  Comparison plots   |
+---------------------+     +-------------------+     +-----------------------+     +---------------------+

Orchestrated by: main.py (run all steps with a single command)
```

---

## Dataset

| Property | Value |
|---|---|
| Type | Synthetic (generated for reproducibility) |
| Rows | 1,200 customers |
| Features | 21 (before engineering) |
| Target | Churn (Yes / No) |
| Churn Rate | ~27% (realistic for telecom) |
| Random Seed | 42 (fully reproducible) |

### Feature Categories

- **Demographics:** gender, SeniorCitizen, Partner, Dependents
- **Account Info:** tenure, Contract, PaperlessBilling, PaymentMethod
- **Services:** PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies
- **Billing:** MonthlyCharges, TotalCharges

---

## Feature Engineering

Five new features are derived from the raw data to improve model performance:

| Feature | Formula | Rationale |
|---|---|---|
| `avg_monthly_charge` | TotalCharges / (tenure + 1) | Captures effective cost per month |
| `tenure_group` | Binned tenure (New/Medium/Long/Very Long) | Simplifies tenure into business-relevant segments |
| `services_count` | Count of "Yes" across 6 service columns | Measures overall service adoption |
| `has_security_bundle` | OnlineSecurity == "Yes" AND TechSupport == "Yes" | Identifies customers with security protection |
| `has_streaming_bundle` | StreamingTV == "Yes" AND StreamingMovies == "Yes" | Identifies entertainment-focused customers |

After engineering, categorical variables are one-hot encoded (`pd.get_dummies`) and numerical features are scaled with `StandardScaler`.

---

## Models & Results

Four models are trained and compared. SMOTE is applied **only on training data** to handle class imbalance correctly.

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.7417 | 0.3721 | 0.3137 | 0.3404 | 0.6787 |
| Random Forest | 0.7792 | 0.4737 | 0.3529 | 0.4045 | 0.6672 |
| **Gradient Boosting** | **0.7458** | **0.4038** | **0.4118** | **0.4078** | **0.6645** |
| SVM | 0.7500 | 0.3548 | 0.2157 | 0.2683 | 0.6677 |

> **Note:** Metrics are from synthetic data with seed 42. F1-scores in the 0.27-0.41 range reflect the challenging class imbalance (~21% churn rate). The model correctly prioritizes **recall** over precision to catch more at-risk customers.

---

## Key Business Insights

Based on model analysis, customers most likely to churn are those with:

1. **Month-to-month contracts** -- No commitment means easy switching
2. **Short tenure (< 12 months)** -- New customers still evaluating alternatives
3. **Fiber optic internet** -- Higher price point may trigger comparison shopping
4. **No security/support bundles** -- Less "sticky" services mean lower switching costs
5. **Electronic check payments** -- Less automated, indicating lower engagement

### Recommendations

- Offer contract upgrade incentives to month-to-month users
- Create dedicated onboarding programs for customers in their first 12 months
- Bundle security + tech support services at a discount
- Review fiber optic pricing vs. market competitors
- Encourage migration from electronic check to automatic payment methods

---

## Installation & Usage

### Prerequisites

- Python 3.9 or higher
- pip (Python package manager)

### Setup

```bash
# Clone the repository
git clone https://github.com/RudraLakhani1103/customer-churn-prediction.git
cd customer-churn-prediction

# Install dependencies
pip install -r requirements.txt

# Run the complete pipeline
python main.py
```

That's it! The pipeline will:
1. Generate synthetic customer data
2. Create 8 EDA visualizations
3. Engineer and encode features
4. Train 4 models and generate comparison plots

### Output Files

```
customer-churn-prediction/
|-- data/
|   |-- telecom_customers.csv      # Raw generated dataset
|   |-- processed_data.csv         # Feature-engineered dataset
|-- plots/
|   |-- 01_churn_distribution.png  # Target variable distribution
|   |-- 02_numerical_distributions.png
|   |-- 03_contract_vs_churn.png
|   |-- 04_internet_service_analysis.png
|   |-- 05_tenure_analysis.png
|   |-- 06_correlation_heatmap.png
|   |-- 07_payment_method_analysis.png
|   |-- 08_demographic_analysis.png
|   |-- cm_logistic_regression.png # Confusion matrices (4 models)
|   |-- cm_random_forest.png
|   |-- cm_gradient_boosting.png
|   |-- cm_svm.png
|   |-- roc_curves.png             # All ROC curves on one plot
|   |-- model_comparison.png       # F1 vs ROC-AUC bar chart
|   |-- feature_importance.png     # Top features for best model
```

---

## Project Structure

```
customer-churn-prediction/
|-- main.py                  # Pipeline orchestrator (run this)
|-- eda.py                   # Exploratory Data Analysis (8 plots)
|-- feature_engineering.py   # Feature creation, encoding, scaling
|-- train_model.py           # Model training, evaluation, plots
|-- requirements.txt         # Python dependencies
|-- README.md                # This file
|-- .gitignore               # Git ignore rules
|-- data/
|   |-- __init__.py
|   |-- generate_data.py     # Synthetic data generator
```

---

## Limitations

- **Synthetic data:** The dataset is artificially generated. Real-world data would have more noise, missing values, and complex feature interactions.
- **No temporal validation:** A production system should use time-based train/test splits to avoid data leakage.
- **Simplified features:** Real telecom datasets include call detail records, network quality metrics, and customer interaction logs.
- **No hyperparameter tuning:** Models use reasonable defaults. Grid search or Bayesian optimization would improve results.
- **Single snapshot:** Real churn prediction requires monitoring over time, not a single point-in-time prediction.

---

## Future Work

- [ ] **Real dataset:** Adapt pipeline for the IBM Telco Customer Churn dataset (7,043 rows)
- [ ] **SHAP explainability:** Add SHAP values for per-customer churn explanations
- [ ] **Streamlit dashboard:** Build an interactive web app for predictions
- [ ] **Survival analysis:** Model time-to-churn, not just binary churn
- [ ] **Hyperparameter tuning:** Implement GridSearchCV or Optuna
- [ ] **Deep learning:** Experiment with a simple neural network baseline
- [ ] **MLflow tracking:** Log experiments, metrics, and model artifacts

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.9+ | Core language |
| pandas | Data manipulation |
| NumPy | Numerical operations |
| scikit-learn | ML models and metrics |
| imbalanced-learn | SMOTE for class balancing |
| matplotlib | Plotting and visualization |
| seaborn | Statistical visualizations |

---

## Author

**Rudra Lakhani**
B.Tech AI & Data Science

---
