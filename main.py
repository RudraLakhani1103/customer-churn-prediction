"""
main.py - Customer Churn Prediction Pipeline
=============================================
This is the main entry point for the entire project.
It runs all the steps in order:
1. Generate synthetic data
2. Perform EDA with visualizations
3. Engineer new features
4. Train and compare ML models

Just run: python main.py

Author: Rudra Lakhani
"""

import time
import os
import sys

# Add project root to path so imports work correctly
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    """Run the complete customer churn prediction pipeline."""
    
    print("\n" + "#" * 65)
    print("#" + " " * 63 + "#")
    print("#   CUSTOMER CHURN PREDICTION - Complete ML Pipeline" + " " * 11 + "#")
    print("#   Author: Rudra Lakhani" + " " * 38 + "#")
    print("#" + " " * 63 + "#")
    print("#" * 65)
    
    start_time = time.time()
    
    # =============================================
    # STEP 1: Generate Synthetic Data
    # =============================================
    print("\n\n>>> STEP 1/4: Generating Synthetic Dataset <<<")
    print("-" * 50)
    
    from data.generate_data import main as generate_data
    df = generate_data()
    
    # =============================================
    # STEP 2: Exploratory Data Analysis
    # =============================================
    print("\n\n>>> STEP 2/4: Exploratory Data Analysis <<<")
    print("-" * 50)
    
    from eda import run_eda
    run_eda()
    
    # =============================================
    # STEP 3: Feature Engineering
    # =============================================
    print("\n\n>>> STEP 3/4: Feature Engineering <<<")
    print("-" * 50)
    
    from feature_engineering import run_feature_engineering
    df_engineered, df_encoded = run_feature_engineering()
    
    # =============================================
    # STEP 4: Model Training & Evaluation
    # =============================================
    print("\n\n>>> STEP 4/4: Model Training & Evaluation <<<")
    print("-" * 50)
    
    from train_model import run_training
    results, best_model = run_training()
    
    # =============================================
    # FINAL SUMMARY
    # =============================================
    elapsed = time.time() - start_time
    
    print("\n\n" + "#" * 65)
    print("#" + " " * 63 + "#")
    print("#   PIPELINE COMPLETED SUCCESSFULLY!" + " " * 28 + "#")
    print("#" + " " * 63 + "#")
    print("#" * 65)
    
    print(f"\n[TIME] Total pipeline execution time: {elapsed:.2f} seconds")
    print(f"[BEST] Best performing model: {best_model}")
    print(f"\n[OUTPUT FILES]")
    print(f"  - data/telecom_customers.csv  (raw dataset)")
    print(f"  - data/processed_data.csv     (feature-engineered dataset)")
    print(f"  - plots/                      (12 visualization plots)")
    print(f"\nThank you for running the pipeline!")


if __name__ == "__main__":
    main()
