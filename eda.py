"""
eda.py - Exploratory Data Analysis for Customer Churn
=====================================================
This script performs extensive EDA on the telecom customer dataset.
I'm creating 8 different visualizations to understand the data better
before building the ML models.

Plots are saved to the plots/ directory.

Author: Rudra Lakhani
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

# Set plotting style - I like the whitegrid style, looks clean
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["font.size"] = 12


def load_data():
    """Load the telecom customer dataset."""
    data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "telecom_customers.csv")
    
    if not os.path.exists(data_path):
        print("[ERROR] Dataset not found! Run generate_data.py first.")
        return None
    
    df = pd.read_csv(data_path)
    print(f"[INFO] Loaded dataset with {df.shape[0]} rows and {df.shape[1]} columns")
    return df


def basic_stats(df):
    """Print basic statistics about the dataset."""
    print("\n" + "=" * 60)
    print("BASIC DATASET STATISTICS")
    print("=" * 60)
    
    print(f"\nDataset Shape: {df.shape}")
    print(f"\nColumn Data Types:")
    print(df.dtypes.value_counts())
    
    print(f"\nMissing Values:")
    missing = df.isnull().sum()
    if missing.sum() == 0:
        print("  No missing values found - great!")
    else:
        print(missing[missing > 0])
    
    print(f"\nNumerical Features Summary:")
    print(df.describe().round(2).to_string())
    
    print(f"\nChurn Distribution:")
    print(df["Churn"].value_counts())
    print(f"Churn Rate: {(df['Churn'] == 'Yes').mean() * 100:.1f}%")


def plot_churn_distribution(df, save_dir):
    """
    Plot 1: Churn distribution - pie chart and bar plot
    This shows the class imbalance in our target variable.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Pie chart
    churn_counts = df["Churn"].value_counts()
    colors = ["#2ecc71", "#e74c3c"]
    axes[0].pie(churn_counts, labels=churn_counts.index, autopct="%1.1f%%",
                colors=colors, startangle=90, explode=(0, 0.05))
    axes[0].set_title("Churn Distribution (Pie Chart)")
    
    # Bar plot
    sns.countplot(x="Churn", data=df, palette=colors, ax=axes[1])
    axes[1].set_title("Churn Distribution (Bar Chart)")
    axes[1].set_xlabel("Churn")
    axes[1].set_ylabel("Count")
    
    # Add count labels on bars
    for p in axes[1].patches:
        axes[1].annotate(f"{int(p.get_height())}", 
                        (p.get_x() + p.get_width() / 2., p.get_height()),
                        ha="center", va="bottom", fontsize=12)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "01_churn_distribution.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("[PLOT 1] Churn distribution saved")


def plot_numerical_distributions(df, save_dir):
    """
    Plot 2: Distribution of numerical features by churn status
    Helps us see if there are clear differences between churned and non-churned customers.
    """
    numerical_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    for idx, col in enumerate(numerical_cols):
        # KDE plot comparing churn vs no churn
        for churn_val in ["No", "Yes"]:
            subset = df[df["Churn"] == churn_val][col]
            axes[idx].hist(subset, bins=30, alpha=0.5, label=f"Churn={churn_val}",
                          color="#2ecc71" if churn_val == "No" else "#e74c3c")
        
        axes[idx].set_title(f"{col} Distribution by Churn")
        axes[idx].set_xlabel(col)
        axes[idx].set_ylabel("Count")
        axes[idx].legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "02_numerical_distributions.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("[PLOT 2] Numerical distributions saved")


def plot_contract_vs_churn(df, save_dir):
    """
    Plot 3: Contract type vs Churn
    I expect month-to-month contracts to have much higher churn rates.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Stacked bar chart
    contract_churn = pd.crosstab(df["Contract"], df["Churn"], normalize="index") * 100
    contract_churn.plot(kind="bar", stacked=True, ax=axes[0], color=["#2ecc71", "#e74c3c"])
    axes[0].set_title("Churn Rate by Contract Type")
    axes[0].set_xlabel("Contract Type")
    axes[0].set_ylabel("Percentage (%)")
    axes[0].legend(title="Churn")
    axes[0].tick_params(axis="x", rotation=45)
    
    # Count plot
    sns.countplot(x="Contract", hue="Churn", data=df, palette=["#2ecc71", "#e74c3c"], ax=axes[1])
    axes[1].set_title("Customer Count by Contract Type and Churn")
    axes[1].set_xlabel("Contract Type")
    axes[1].set_ylabel("Count")
    axes[1].tick_params(axis="x", rotation=45)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "03_contract_vs_churn.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("[PLOT 3] Contract vs Churn saved")


def plot_internet_service_analysis(df, save_dir):
    """
    Plot 4: Internet service type analysis
    Fiber optic customers might churn more (higher price, more alternatives).
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Churn rate by internet service
    internet_churn = df.groupby("InternetService")["Churn"].apply(
        lambda x: (x == "Yes").mean() * 100
    ).sort_values(ascending=False)
    
    bars = axes[0].bar(internet_churn.index, internet_churn.values, color=["#e74c3c", "#f39c12", "#2ecc71"])
    axes[0].set_title("Churn Rate by Internet Service Type")
    axes[0].set_xlabel("Internet Service")
    axes[0].set_ylabel("Churn Rate (%)")
    
    # Add percentage labels
    for bar, val in zip(bars, internet_churn.values):
        axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
                    f"{val:.1f}%", ha="center", fontsize=11)
    
    # Monthly charges by internet service and churn
    sns.boxplot(x="InternetService", y="MonthlyCharges", hue="Churn", data=df,
                palette=["#2ecc71", "#e74c3c"], ax=axes[1])
    axes[1].set_title("Monthly Charges by Internet Service & Churn")
    axes[1].set_xlabel("Internet Service")
    axes[1].set_ylabel("Monthly Charges ($)")
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "04_internet_service_analysis.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("[PLOT 4] Internet service analysis saved")


def plot_tenure_analysis(df, save_dir):
    """
    Plot 5: Tenure analysis - how long customers stay before churning
    New customers probably churn more than long-term ones.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # KDE plot of tenure by churn
    for churn_val, color in [("No", "#2ecc71"), ("Yes", "#e74c3c")]:
        subset = df[df["Churn"] == churn_val]["tenure"]
        sns.kdeplot(subset, ax=axes[0], label=f"Churn={churn_val}", color=color, fill=True, alpha=0.3)
    
    axes[0].set_title("Tenure Distribution by Churn Status")
    axes[0].set_xlabel("Tenure (months)")
    axes[0].set_ylabel("Density")
    axes[0].legend()
    
    # Average tenure by contract type and churn
    tenure_summary = df.groupby(["Contract", "Churn"])["tenure"].mean().unstack()
    tenure_summary.plot(kind="bar", ax=axes[1], color=["#2ecc71", "#e74c3c"])
    axes[1].set_title("Average Tenure by Contract Type & Churn")
    axes[1].set_xlabel("Contract Type")
    axes[1].set_ylabel("Average Tenure (months)")
    axes[1].tick_params(axis="x", rotation=45)
    axes[1].legend(title="Churn")
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "05_tenure_analysis.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("[PLOT 5] Tenure analysis saved")


def plot_correlation_heatmap(df, save_dir):
    """
    Plot 6: Correlation heatmap for numerical features
    This helps identify which features are correlated with each other.
    """
    # Select only numerical columns + encode churn as 0/1
    df_num = df.copy()
    df_num["Churn_encoded"] = (df_num["Churn"] == "Yes").astype(int)
    
    numerical_cols = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges", "Churn_encoded"]
    corr_matrix = df_num[numerical_cols].corr()
    
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr_matrix, annot=True, cmap="RdYlGn_r", center=0, fmt=".2f",
                square=True, linewidths=0.5, ax=ax)
    ax.set_title("Correlation Heatmap of Numerical Features")
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "06_correlation_heatmap.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("[PLOT 6] Correlation heatmap saved")


def plot_payment_method_analysis(df, save_dir):
    """
    Plot 7: Payment method vs churn
    Electronic check users might have higher churn - they're less committed.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Calculate churn rate by payment method
    payment_churn = df.groupby("PaymentMethod")["Churn"].apply(
        lambda x: (x == "Yes").mean() * 100
    ).sort_values(ascending=False)
    
    colors = ["#e74c3c" if v > 30 else "#f39c12" if v > 20 else "#2ecc71" for v in payment_churn.values]
    bars = ax.barh(payment_churn.index, payment_churn.values, color=colors)
    
    ax.set_title("Churn Rate by Payment Method")
    ax.set_xlabel("Churn Rate (%)")
    ax.set_ylabel("Payment Method")
    
    # Add percentage labels
    for bar, val in zip(bars, payment_churn.values):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2.,
                f"{val:.1f}%", ha="left", va="center", fontsize=11)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "07_payment_method_analysis.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("[PLOT 7] Payment method analysis saved")


def plot_demographic_analysis(df, save_dir):
    """
    Plot 8: Demographics analysis - gender, senior citizen, partner, dependents
    Let's see how demographic factors affect churn.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    demographic_cols = ["gender", "SeniorCitizen", "Partner", "Dependents"]
    
    for idx, col in enumerate(demographic_cols):
        row, col_idx = idx // 2, idx % 2
        ax = axes[row][col_idx]
        
        # Calculate churn rate for each category
        churn_rate = df.groupby(col)["Churn"].apply(
            lambda x: (x == "Yes").mean() * 100
        )
        
        bars = ax.bar(churn_rate.index.astype(str), churn_rate.values, 
                      color=["#3498db", "#e74c3c"] if len(churn_rate) == 2 else ["#3498db"])
        
        ax.set_title(f"Churn Rate by {col}")
        ax.set_xlabel(col)
        ax.set_ylabel("Churn Rate (%)")
        
        # Add percentage labels
        for bar, val in zip(bars, churn_rate.values):
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
                    f"{val:.1f}%", ha="center", fontsize=11)
    
    plt.suptitle("Churn Rate by Demographic Features", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "08_demographic_analysis.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("[PLOT 8] Demographic analysis saved")


def run_eda():
    """Run the full EDA pipeline."""
    print("\n" + "=" * 60)
    print("  EXPLORATORY DATA ANALYSIS - Customer Churn")
    print("=" * 60)
    
    # Load data
    df = load_data()
    if df is None:
        return
    
    # Print basic statistics
    basic_stats(df)
    
    # Create plots directory
    save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
    os.makedirs(save_dir, exist_ok=True)
    print(f"\n[INFO] Saving plots to: {save_dir}")
    
    # Generate all plots
    print("\n--- Generating Visualizations ---")
    plot_churn_distribution(df, save_dir)
    plot_numerical_distributions(df, save_dir)
    plot_contract_vs_churn(df, save_dir)
    plot_internet_service_analysis(df, save_dir)
    plot_tenure_analysis(df, save_dir)
    plot_correlation_heatmap(df, save_dir)
    plot_payment_method_analysis(df, save_dir)
    plot_demographic_analysis(df, save_dir)
    
    print(f"\n[SUCCESS] All 8 plots saved to {save_dir}/")
    print("=" * 60)


if __name__ == "__main__":
    run_eda()
