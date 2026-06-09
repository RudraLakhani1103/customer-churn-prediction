"""
feature_engineering.py - Feature Engineering Pipeline
=====================================================
This script transforms the raw telecom customer dataset into
ML-ready features. It creates new derived features, encodes
categorical variables, and scales numerical ones.

Steps:
  1. Load raw data from data/telecom_customers.csv
  2. Create 5 derived features (avg_monthly_charge, tenure_group, etc.)
  3. Convert target variable (Churn) to binary 0/1
  4. Drop customerID (not useful for modeling)
  5. One-hot encode all remaining categorical columns
  6. Scale numerical features with StandardScaler
  7. Save the final processed dataset to data/processed_data.csv

Author: Rudra Lakhani
"""

import pandas as pd
import numpy as np
import os
import warnings

from sklearn.preprocessing import StandardScaler

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")


def load_raw_data():
    """
    Load the raw telecom customer dataset.

    Returns:
        pd.DataFrame or None if the file is missing.
    """
    # Build the path relative to THIS script's location
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, "data", "telecom_customers.csv")

    if not os.path.exists(data_path):
        print("[ERROR] Raw dataset not found at:", data_path)
        print("        Please run generate_data.py first.")
        return None

    df = pd.read_csv(data_path, encoding="utf-8")
    print(f"[INFO] Loaded raw dataset: {df.shape[0]} rows x {df.shape[1]} columns")
    return df


def create_derived_features(df):
    """
    Create 5 new features from the existing columns.

    New features:
      - avg_monthly_charge : TotalCharges / (tenure + 1)
      - tenure_group       : Categorical bin for tenure
      - services_count     : Number of 'Yes' services subscribed
      - has_security_bundle: 1 if OnlineSecurity AND TechSupport are both 'Yes'
      - has_streaming_bundle: 1 if StreamingTV AND StreamingMovies are both 'Yes'

    Args:
        df: Raw DataFrame (modified in-place and returned).

    Returns:
        pd.DataFrame with new features added.
    """
    # --- 1. Average Monthly Charge ---
    # Divide TotalCharges by (tenure + 1) to avoid division by zero
    df["avg_monthly_charge"] = df["TotalCharges"] / (df["tenure"] + 1)
    df["avg_monthly_charge"] = df["avg_monthly_charge"].round(2)

    # --- 2. Tenure Group (categorical bins) ---
    # New = 0-12 months, Medium = 13-24, Long = 25-48, Very Long = 49+
    bins = [0, 12, 24, 48, np.inf]
    labels = ["New", "Medium", "Long", "Very Long"]
    df["tenure_group"] = pd.cut(
        df["tenure"], bins=bins, labels=labels, include_lowest=True
    )

    # --- 3. Services Count ---
    # Count how many optional services the customer subscribes to
    service_columns = [
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies"
    ]
    # Only count explicit "Yes" values (not "No internet service")
    df["services_count"] = df[service_columns].apply(
        lambda row: (row == "Yes").sum(), axis=1
    )

    # --- 4. Security Bundle ---
    # 1 if the customer has BOTH OnlineSecurity and TechSupport
    df["has_security_bundle"] = (
        (df["OnlineSecurity"] == "Yes") & (df["TechSupport"] == "Yes")
    ).astype(int)

    # --- 5. Streaming Bundle ---
    # 1 if the customer has BOTH StreamingTV and StreamingMovies
    df["has_streaming_bundle"] = (
        (df["StreamingTV"] == "Yes") & (df["StreamingMovies"] == "Yes")
    ).astype(int)

    print("[INFO] Created 5 derived features:")
    print("       - avg_monthly_charge  (TotalCharges / (tenure+1))")
    print("       - tenure_group        (New / Medium / Long / Very Long)")
    print("       - services_count      (count of subscribed services)")
    print("       - has_security_bundle (OnlineSecurity + TechSupport)")
    print("       - has_streaming_bundle(StreamingTV + StreamingMovies)")

    return df


def encode_and_scale(df):
    """
    Encode categorical variables and scale numerical features.

    Steps:
      1. Convert Churn: 'Yes' -> 1, 'No' -> 0
      2. Drop customerID
      3. One-hot encode all remaining categorical columns (drop_first=True)
      4. StandardScaler on tenure, MonthlyCharges, TotalCharges, avg_monthly_charge

    Args:
        df: DataFrame with engineered features.

    Returns:
        pd.DataFrame fully encoded and scaled, ready for modeling.
    """
    df_encoded = df.copy()

    # --- Convert target variable to binary ---
    df_encoded["Churn"] = df_encoded["Churn"].map({"Yes": 1, "No": 0})
    print(f"[INFO] Churn converted to binary: 0={(df_encoded['Churn']==0).sum()}, "
          f"1={(df_encoded['Churn']==1).sum()}")

    # --- Drop customerID (it's just an identifier, not a feature) ---
    if "customerID" in df_encoded.columns:
        df_encoded = df_encoded.drop(columns=["customerID"])
        print("[INFO] Dropped customerID column")

    # --- One-hot encode categorical columns ---
    # Identify remaining categorical columns (object + category dtypes)
    cat_columns = df_encoded.select_dtypes(include=["object", "category"]).columns.tolist()
    print(f"[INFO] One-hot encoding {len(cat_columns)} categorical columns: {cat_columns}")

    df_encoded = pd.get_dummies(df_encoded, columns=cat_columns, drop_first=True)

    # Make sure all column names are strings (get_dummies can create tuples sometimes)
    df_encoded.columns = [str(col) for col in df_encoded.columns]

    # --- Scale numerical features ---
    numerical_features = ["tenure", "MonthlyCharges", "TotalCharges", "avg_monthly_charge"]
    scaler = StandardScaler()

    # Fit and transform the numerical columns
    df_encoded[numerical_features] = scaler.fit_transform(df_encoded[numerical_features])
    print(f"[INFO] Scaled numerical features: {numerical_features}")

    return df_encoded


def save_processed_data(df_encoded):
    """Save the fully processed dataset to data/processed_data.csv."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(base_dir, "data", "processed_data.csv")

    df_encoded.to_csv(output_path, index=False, encoding="utf-8")
    print(f"[INFO] Processed data saved to: {output_path}")


def run_feature_engineering():
    """
    Main feature engineering pipeline.

    This is the entry point called by main.py.

    Returns:
        tuple: (df_engineered, df_encoded)
          - df_engineered: DataFrame with derived features (before encoding)
          - df_encoded: DataFrame after one-hot encoding + scaling (ML-ready)
    """
    print("\n" + "=" * 60)
    print("  FEATURE ENGINEERING PIPELINE")
    print("=" * 60)

    # Step 1: Load raw data
    df = load_raw_data()
    if df is None:
        return None, None

    original_features = df.shape[1]

    # Step 2: Create derived features
    df_engineered = create_derived_features(df)
    engineered_features = df_engineered.shape[1]
    new_features = engineered_features - original_features

    # Step 3: Encode and scale
    df_encoded = encode_and_scale(df_engineered)
    total_features = df_encoded.shape[1]

    # Step 4: Save processed data
    save_processed_data(df_encoded)

    # Print summary
    print("\n" + "-" * 50)
    print("FEATURE ENGINEERING SUMMARY")
    print("-" * 50)
    print(f"  Original features  : {original_features}")
    print(f"  New features added : {new_features}")
    print(f"  After engineering  : {engineered_features}")
    print(f"  After encoding     : {total_features} (includes one-hot columns)")
    print(f"  Final dataset shape: {df_encoded.shape}")
    print("-" * 50)

    print("\n[SUCCESS] Feature engineering complete!")
    print("=" * 60)

    return df_engineered, df_encoded


if __name__ == "__main__":
    df_eng, df_enc = run_feature_engineering()
    if df_enc is not None:
        print("\nEngineered DataFrame columns:")
        print(df_eng.columns.tolist())
        print(f"\nEncoded DataFrame shape: {df_enc.shape}")
        print("Encoded DataFrame columns:")
        print(df_enc.columns.tolist())
