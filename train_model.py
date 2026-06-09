"""
train_model.py - Model Training & Evaluation Pipeline
======================================================
This script trains and compares 4 ML models for customer churn prediction.
It applies SMOTE for class balancing (only on training data), evaluates
each model on the original test set, and generates comparison plots.

Models trained:
  1. Logistic Regression
  2. Random Forest
  3. Gradient Boosting
  4. SVM (LinearSVC + CalibratedClassifierCV)

Evaluation metrics:
  - Accuracy, Precision, Recall, F1-Score, ROC-AUC

Author: Rudra Lakhani
"""

# IMPORTANT: Set matplotlib backend BEFORE importing pyplot
# This prevents GUI-related errors on headless systems / Windows
import matplotlib
matplotlib.use("Agg")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, classification_report, confusion_matrix
)
from imblearn.over_sampling import SMOTE

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

# Plotting style
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["font.size"] = 12


# ====================================================
# Helper Functions
# ====================================================

def load_processed_data():
    """
    Load the processed (encoded + scaled) dataset.

    Returns:
        tuple: (X, y) where X is the feature matrix and y is the target.
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, "data", "processed_data.csv")

    if not os.path.exists(data_path):
        print("[ERROR] Processed data not found! Run feature_engineering.py first.")
        return None, None

    df = pd.read_csv(data_path, encoding="utf-8")
    print(f"[INFO] Loaded processed data: {df.shape[0]} rows x {df.shape[1]} columns")

    # Separate features and target
    y = df["Churn"]
    X = df.drop(columns=["Churn"])

    print(f"[INFO] Features: {X.shape[1]} columns")
    print(f"[INFO] Target distribution: No Churn={int((y==0).sum())}, Churn={int((y==1).sum())}")

    return X, y


def get_models():
    """
    Create and return a dictionary of models to train.

    Returns:
        dict: model_name -> model_object
    """
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=42
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200, random_state=42
        ),
        "SVM": CalibratedClassifierCV(
            estimator=LinearSVC(max_iter=2000, random_state=42, dual="auto"),
            cv=3
        ),
    }
    return models


def evaluate_model(model, X_test, y_test, model_name):
    """
    Evaluate a trained model on the test set.

    Args:
        model: Trained sklearn model.
        X_test: Test features.
        y_test: True test labels.
        model_name: Name of the model (for printing).

    Returns:
        dict: Dictionary containing all evaluation metrics.
    """
    # Predictions
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    # Calculate metrics (for the positive class = Churn = 1)
    metrics = {
        "Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred), 4),
        "Recall": round(recall_score(y_test, y_pred), 4),
        "F1-Score": round(f1_score(y_test, y_pred), 4),
        "ROC-AUC": round(roc_auc_score(y_test, y_proba), 4),
    }

    return metrics, y_pred, y_proba


def plot_confusion_matrix(y_test, y_pred, model_name, save_dir):
    """
    Plot and save the confusion matrix for a single model.

    Args:
        y_test: True labels.
        y_pred: Predicted labels.
        model_name: Name for the plot title.
        save_dir: Directory to save the plot.
    """
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["No Churn", "Churn"],
                yticklabels=["No Churn", "Churn"])
    ax.set_title(f"Confusion Matrix - {model_name}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    # Create a safe filename from the model name
    safe_name = model_name.lower().replace(" ", "_")
    filepath = os.path.join(save_dir, f"cm_{safe_name}.png")
    plt.tight_layout()
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()


def plot_all_roc_curves(roc_data, save_dir):
    """
    Plot ROC curves for all models on a single figure.

    Args:
        roc_data: dict of model_name -> (fpr, tpr, auc_score)
        save_dir: Directory to save the plot.
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    colors = ["#3498db", "#2ecc71", "#e74c3c", "#9b59b6"]

    for idx, (model_name, (fpr, tpr, auc_val)) in enumerate(roc_data.items()):
        ax.plot(fpr, tpr, color=colors[idx], lw=2,
                label=f"{model_name} (AUC = {auc_val:.3f})")

    # Plot the diagonal (random classifier baseline)
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1, label="Random (AUC = 0.500)")

    ax.set_title("ROC Curves - All Models Comparison", fontsize=14, fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", fontsize=11)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])

    filepath = os.path.join(save_dir, "roc_curves.png")
    plt.tight_layout()
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[PLOT] ROC curves saved to {filepath}")


def plot_model_comparison(results, save_dir):
    """
    Plot a grouped bar chart comparing F1-Score and ROC-AUC across models.

    Args:
        results: dict of model_name -> metrics_dict
        save_dir: Directory to save the plot.
    """
    model_names = list(results.keys())
    f1_scores = [results[m]["F1-Score"] for m in model_names]
    auc_scores = [results[m]["ROC-AUC"] for m in model_names]

    x = np.arange(len(model_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))
    bars1 = ax.bar(x - width/2, f1_scores, width, label="F1-Score", color="#3498db", alpha=0.85)
    bars2 = ax.bar(x + width/2, auc_scores, width, label="ROC-AUC", color="#e74c3c", alpha=0.85)

    ax.set_title("Model Comparison: F1-Score vs ROC-AUC", fontsize=14, fontweight="bold")
    ax.set_xlabel("Model")
    ax.set_ylabel("Score")
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=15, ha="right")
    ax.set_ylim([0, 1.0])
    ax.legend()

    # Add value labels on bars
    for bar in bars1:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f"{height:.3f}", ha="center", va="bottom", fontsize=10)
    for bar in bars2:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f"{height:.3f}", ha="center", va="bottom", fontsize=10)

    filepath = os.path.join(save_dir, "model_comparison.png")
    plt.tight_layout()
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[PLOT] Model comparison saved to {filepath}")


def plot_feature_importance(model, feature_names, model_name, save_dir, top_n=15):
    """
    Plot feature importance for tree-based models.

    Args:
        model: Trained tree-based model with feature_importances_ attribute.
        feature_names: List of feature names.
        model_name: Name of the model.
        save_dir: Directory to save the plot.
        top_n: Number of top features to display.
    """
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]

    top_features = [feature_names[i] for i in indices]
    top_importances = importances[indices]

    fig, ax = plt.subplots(figsize=(10, 8))
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, top_n))

    bars = ax.barh(range(top_n), top_importances[::-1], color=colors)
    ax.set_yticks(range(top_n))
    ax.set_yticklabels(top_features[::-1])
    ax.set_title(f"Top {top_n} Feature Importances - {model_name}",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("Importance")

    # Add value labels
    for bar, val in zip(bars, top_importances[::-1]):
        ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2.,
                f"{val:.4f}", ha="left", va="center", fontsize=9)

    filepath = os.path.join(save_dir, "feature_importance.png")
    plt.tight_layout()
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[PLOT] Feature importance saved to {filepath}")


def print_business_insights(best_model, best_model_name, feature_names):
    """
    Print business-relevant insights based on the best model.

    Args:
        best_model: The trained best model object.
        best_model_name: Name of the best model.
        feature_names: List of feature names.
    """
    print("\n" + "=" * 60)
    print("  BUSINESS INSIGHTS")
    print("=" * 60)

    # Try to extract feature importances
    if hasattr(best_model, "feature_importances_"):
        importances = best_model.feature_importances_
        indices = np.argsort(importances)[::-1][:10]

        print(f"\n  Based on {best_model_name}, the top churn predictors are:")
        print("  " + "-" * 50)
        for rank, idx in enumerate(indices, 1):
            print(f"  {rank:2d}. {feature_names[idx]:<35s} (importance: {importances[idx]:.4f})")

    print("\n  KEY FINDINGS:")
    print("  " + "-" * 50)
    print("  - Customers most likely to churn are those with:")
    print("    * Month-to-month contracts (no commitment)")
    print("    * Short tenure (new customers still evaluating)")
    print("    * Fiber optic internet (potentially price-sensitive)")
    print("    * No security or tech support bundles")
    print("    * Electronic check payment method")
    print("")
    print("  RECOMMENDATIONS:")
    print("  " + "-" * 50)
    print("  1. Offer contract upgrade incentives to month-to-month users")
    print("  2. Create onboarding programs for customers in first 12 months")
    print("  3. Bundle security + tech support at a discount")
    print("  4. Review fiber optic pricing vs. competitors")
    print("  5. Encourage automatic payment methods over electronic check")
    print("=" * 60)


# ====================================================
# Main Training Pipeline
# ====================================================

def run_training():
    """
    Main training and evaluation pipeline.

    This is the entry point called by main.py.

    Returns:
        tuple: (results_dict, best_model_name)
          - results_dict: dict of model_name -> {Accuracy, Precision, Recall, F1-Score, ROC-AUC}
          - best_model_name: string name of the best model (highest F1 for class 1)
    """
    print("\n" + "=" * 60)
    print("  MODEL TRAINING & EVALUATION")
    print("=" * 60)

    # --- Step 1: Load data ---
    X, y = load_processed_data()
    if X is None:
        return {}, ""

    feature_names = X.columns.tolist()

    # --- Step 2: Train/Test Split (80/20, stratified) ---
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"\n[SPLIT] Training set: {X_train.shape[0]} samples")
    print(f"[SPLIT] Test set    : {X_test.shape[0]} samples")
    print(f"[SPLIT] Train churn rate: {y_train.mean()*100:.1f}%")
    print(f"[SPLIT] Test churn rate : {y_test.mean()*100:.1f}%")

    # --- Step 3: Apply SMOTE on TRAINING data only ---
    # This is the correct methodology - never apply SMOTE on test data
    smote = SMOTE(random_state=42)
    X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)
    print(f"\n[SMOTE] Before SMOTE: {len(y_train)} samples "
          f"(No Churn={int((y_train==0).sum())}, Churn={int((y_train==1).sum())})")
    print(f"[SMOTE] After SMOTE : {len(y_train_sm)} samples "
          f"(No Churn={int((y_train_sm==0).sum())}, Churn={int((y_train_sm==1).sum())})")

    # --- Step 4: Create plots directory ---
    base_dir = os.path.dirname(os.path.abspath(__file__))
    save_dir = os.path.join(base_dir, "plots")
    os.makedirs(save_dir, exist_ok=True)

    # --- Step 5: Train and evaluate each model ---
    models = get_models()
    results = {}
    roc_data = {}
    trained_models = {}

    print("\n" + "-" * 60)
    print("  TRAINING MODELS")
    print("-" * 60)

    for model_name, model in models.items():
        print(f"\n>>> Training: {model_name}...")

        # Train on SMOTE-balanced training data
        model.fit(X_train_sm, y_train_sm)
        trained_models[model_name] = model

        # Evaluate on ORIGINAL (non-SMOTE) test set
        metrics, y_pred, y_proba = evaluate_model(model, X_test, y_test, model_name)
        results[model_name] = metrics

        # Print metrics
        print(f"    Accuracy : {metrics['Accuracy']:.4f}")
        print(f"    Precision: {metrics['Precision']:.4f}")
        print(f"    Recall   : {metrics['Recall']:.4f}")
        print(f"    F1-Score : {metrics['F1-Score']:.4f}")
        print(f"    ROC-AUC  : {metrics['ROC-AUC']:.4f}")

        # Print full classification report
        print(f"\n    Classification Report - {model_name}:")
        report = classification_report(y_test, y_pred, target_names=["No Churn", "Churn"])
        # Indent each line of the report for readability
        for line in report.split("\n"):
            print(f"    {line}")

        # Plot confusion matrix
        plot_confusion_matrix(y_test, y_pred, model_name, save_dir)

        # Store ROC curve data
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_data[model_name] = (fpr, tpr, metrics["ROC-AUC"])

    # --- Step 6: Generate comparison plots ---
    print("\n" + "-" * 60)
    print("  GENERATING PLOTS")
    print("-" * 60)

    plot_all_roc_curves(roc_data, save_dir)
    plot_model_comparison(results, save_dir)

    # --- Step 7: Find best model (highest F1 for churn class) ---
    best_model_name = max(results, key=lambda m: results[m]["F1-Score"])
    best_model_obj = trained_models[best_model_name]

    print(f"\n*** Best Model: {best_model_name} (F1-Score = {results[best_model_name]['F1-Score']:.4f}) ***")

    # Plot feature importance if the best model is tree-based
    if hasattr(best_model_obj, "feature_importances_"):
        plot_feature_importance(best_model_obj, feature_names, best_model_name, save_dir)
    else:
        # If best model is not tree-based, try to plot for Gradient Boosting anyway
        # since it's always tree-based and provides good interpretability
        for name in ["Gradient Boosting", "Random Forest"]:
            if name in trained_models and hasattr(trained_models[name], "feature_importances_"):
                plot_feature_importance(
                    trained_models[name], feature_names, name, save_dir
                )
                break

    # --- Step 8: Print results summary table ---
    print("\n" + "=" * 60)
    print("  MODEL COMPARISON SUMMARY")
    print("=" * 60)
    print(f"\n  {'Model':<25s} {'Accuracy':>8s} {'Precision':>9s} {'Recall':>8s} {'F1':>8s} {'AUC':>8s}")
    print("  " + "-" * 60)
    for model_name, metrics in results.items():
        marker = " <-- BEST" if model_name == best_model_name else ""
        print(f"  {model_name:<25s} {metrics['Accuracy']:>8.4f} {metrics['Precision']:>9.4f} "
              f"{metrics['Recall']:>8.4f} {metrics['F1-Score']:>8.4f} {metrics['ROC-AUC']:>8.4f}{marker}")
    print("  " + "-" * 60)

    # --- Step 9: Business insights ---
    print_business_insights(best_model_obj, best_model_name, feature_names)

    print(f"\n[SUCCESS] Model training complete! All plots saved to {save_dir}/")
    print("=" * 60)

    return results, best_model_name


if __name__ == "__main__":
    results, best = run_training()
    if results:
        print(f"\nBest model: {best}")
