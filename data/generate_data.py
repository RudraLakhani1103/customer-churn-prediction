"""
generate_data.py - Synthetic Telecom Customer Dataset Generator
===============================================================
This script generates a realistic synthetic telecom customer dataset
with ~1000 rows and features commonly found in churn prediction problems.

The dataset mimics real-world telecom data with correlated features
and a ~27% churn rate (which is typical in the telecom industry).

Author: Rudra Lakhani
"""

import numpy as np
import pandas as pd
import os

def generate_telecom_data(n_customers=1200, random_state=42):
    """
    Generate a synthetic telecom customer dataset.
    
    Parameters:
    -----------
    n_customers : int
        Number of customer records to generate
    random_state : int
        Random seed for reproducibility
    
    Returns:
    --------
    pd.DataFrame : Generated dataset
    """
    np.random.seed(random_state)
    print(f"[INFO] Generating synthetic data for {n_customers} customers...")
    
    # --- Customer Demographics ---
    # CustomerID - unique identifier
    customer_ids = [f"CUST-{str(i).zfill(5)}" for i in range(1, n_customers + 1)]
    
    # Gender - roughly 50/50 split
    gender = np.random.choice(["Male", "Female"], size=n_customers, p=[0.5, 0.5])
    
    # SeniorCitizen - about 16% are senior citizens (65+)
    senior_citizen = np.random.choice([0, 1], size=n_customers, p=[0.84, 0.16])
    
    # Partner - about 48% have a partner
    partner = np.random.choice(["Yes", "No"], size=n_customers, p=[0.48, 0.52])
    
    # Dependents - about 30% have dependents
    dependents = np.random.choice(["Yes", "No"], size=n_customers, p=[0.30, 0.70])
    
    # --- Account Information ---
    # Tenure (months) - how long they've been a customer (1-72 months)
    # Using a bimodal distribution to mimic real data (new and long-term customers)
    tenure_new = np.random.exponential(scale=8, size=int(n_customers * 0.4)).astype(int) + 1
    tenure_old = np.random.normal(loc=50, scale=15, size=int(n_customers * 0.6)).astype(int)
    tenure = np.concatenate([tenure_new, tenure_old])
    np.random.shuffle(tenure)
    tenure = tenure[:n_customers]
    tenure = np.clip(tenure, 1, 72)  # clip to valid range
    
    # Contract type - affects churn significantly
    contract = np.random.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_customers,
        p=[0.53, 0.21, 0.26]
    )
    
    # --- Service Information ---
    # PhoneService
    phone_service = np.random.choice(["Yes", "No"], size=n_customers, p=[0.90, 0.10])
    
    # MultipleLines (only if phone service)
    multiple_lines = np.where(
        phone_service == "No",
        "No phone service",
        np.random.choice(["Yes", "No"], size=n_customers, p=[0.42, 0.58])
    )
    
    # InternetService
    internet_service = np.random.choice(
        ["DSL", "Fiber optic", "No"],
        size=n_customers,
        p=[0.34, 0.44, 0.22]
    )
    
    # Online Security (only if internet service)
    online_security = np.where(
        internet_service == "No",
        "No internet service",
        np.random.choice(["Yes", "No"], size=n_customers, p=[0.35, 0.65])
    )
    
    # Online Backup
    online_backup = np.where(
        internet_service == "No",
        "No internet service",
        np.random.choice(["Yes", "No"], size=n_customers, p=[0.37, 0.63])
    )
    
    # Device Protection
    device_protection = np.where(
        internet_service == "No",
        "No internet service",
        np.random.choice(["Yes", "No"], size=n_customers, p=[0.34, 0.66])
    )
    
    # Tech Support
    tech_support = np.where(
        internet_service == "No",
        "No internet service",
        np.random.choice(["Yes", "No"], size=n_customers, p=[0.33, 0.67])
    )
    
    # Streaming TV
    streaming_tv = np.where(
        internet_service == "No",
        "No internet service",
        np.random.choice(["Yes", "No"], size=n_customers, p=[0.39, 0.61])
    )
    
    # Streaming Movies
    streaming_movies = np.where(
        internet_service == "No",
        "No internet service",
        np.random.choice(["Yes", "No"], size=n_customers, p=[0.40, 0.60])
    )
    
    # --- Billing Information ---
    # PaperlessBilling
    paperless_billing = np.random.choice(["Yes", "No"], size=n_customers, p=[0.59, 0.41])
    
    # PaymentMethod
    payment_method = np.random.choice(
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        size=n_customers,
        p=[0.34, 0.23, 0.22, 0.21]
    )
    
    # MonthlyCharges - depends on services subscribed
    # Base charge + additional for each service
    monthly_charges = np.random.uniform(18, 25, size=n_customers)  # base charge
    
    # Add charges based on internet service type
    monthly_charges = np.where(internet_service == "DSL", monthly_charges + 20, monthly_charges)
    monthly_charges = np.where(internet_service == "Fiber optic", monthly_charges + 40, monthly_charges)
    
    # Add charges for additional services
    monthly_charges = np.where(online_security == "Yes", monthly_charges + np.random.uniform(5, 10, n_customers), monthly_charges)
    monthly_charges = np.where(online_backup == "Yes", monthly_charges + np.random.uniform(5, 10, n_customers), monthly_charges)
    monthly_charges = np.where(device_protection == "Yes", monthly_charges + np.random.uniform(5, 8, n_customers), monthly_charges)
    monthly_charges = np.where(tech_support == "Yes", monthly_charges + np.random.uniform(5, 10, n_customers), monthly_charges)
    monthly_charges = np.where(streaming_tv == "Yes", monthly_charges + np.random.uniform(8, 15, n_customers), monthly_charges)
    monthly_charges = np.where(streaming_movies == "Yes", monthly_charges + np.random.uniform(8, 15, n_customers), monthly_charges)
    monthly_charges = np.where(multiple_lines == "Yes", monthly_charges + np.random.uniform(5, 10, n_customers), monthly_charges)
    
    monthly_charges = np.round(monthly_charges, 2)
    
    # TotalCharges = tenure * monthly_charges (with some noise)
    total_charges = tenure * monthly_charges * np.random.uniform(0.9, 1.1, size=n_customers)
    total_charges = np.round(total_charges, 2)
    
    # --- Churn Target Variable ---
    # Churn depends on multiple factors (to make it realistic)
    # Higher churn for: month-to-month contracts, fiber optic, no security/support,
    # electronic check, short tenure, high monthly charges
    
    churn_prob = np.full(n_customers, 0.15)  # base churn probability
    
    # Contract type is the strongest predictor
    churn_prob = np.where(contract == "Month-to-month", churn_prob + 0.20, churn_prob)
    churn_prob = np.where(contract == "Two year", churn_prob - 0.10, churn_prob)
    
    # Internet service type
    churn_prob = np.where(internet_service == "Fiber optic", churn_prob + 0.10, churn_prob)
    churn_prob = np.where(internet_service == "No", churn_prob - 0.08, churn_prob)
    
    # Support services reduce churn
    churn_prob = np.where(online_security == "Yes", churn_prob - 0.05, churn_prob)
    churn_prob = np.where(tech_support == "Yes", churn_prob - 0.05, churn_prob)
    
    # Payment method
    churn_prob = np.where(payment_method == "Electronic check", churn_prob + 0.08, churn_prob)
    
    # Tenure effect - longer tenure = lower churn
    tenure_effect = -0.003 * tenure
    churn_prob = churn_prob + tenure_effect
    
    # Senior citizens churn more
    churn_prob = np.where(senior_citizen == 1, churn_prob + 0.05, churn_prob)
    
    # No dependents/partner = higher churn
    churn_prob = np.where(dependents == "No", churn_prob + 0.03, churn_prob)
    
    # Paperless billing slight effect
    churn_prob = np.where(paperless_billing == "Yes", churn_prob + 0.03, churn_prob)
    
    # Clip probabilities to valid range
    churn_prob = np.clip(churn_prob, 0.02, 0.85)
    
    # Generate churn labels based on calculated probabilities
    churn = np.random.binomial(1, churn_prob)
    churn_labels = np.where(churn == 1, "Yes", "No")
    
    # --- Build DataFrame ---
    df = pd.DataFrame({
        "customerID": customer_ids,
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
        "Churn": churn_labels
    })
    
    return df


def main():
    """Generate and save the telecom customer dataset."""
    # Generate the data
    df = generate_telecom_data(n_customers=1200)
    
    # Print some basic stats
    print(f"\n[INFO] Dataset Shape: {df.shape}")
    print(f"[INFO] Churn Distribution:")
    churn_counts = df["Churn"].value_counts()
    for label, count in churn_counts.items():
        pct = count / len(df) * 100
        print(f"       {label}: {count} ({pct:.1f}%)")
    
    print(f"\n[INFO] Feature types:")
    print(f"       Numerical: {df.select_dtypes(include=[np.number]).columns.tolist()}")
    print(f"       Categorical: {df.select_dtypes(include=['object']).columns.tolist()}")
    
    # Save the dataset
    output_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(output_dir, "telecom_customers.csv")
    df.to_csv(output_path, index=False)
    print(f"\n[SUCCESS] Dataset saved to: {output_path}")
    print(f"[INFO] First 5 rows:")
    print(df.head().to_string())
    
    return df


if __name__ == "__main__":
    main()
