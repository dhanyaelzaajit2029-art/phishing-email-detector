"""Model training and evaluation pipeline for Phishing Email Detection."""

import os
import sys
import json
import argparse
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server/script plotting
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# Add parent directory to path if run as script
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.preprocessing import load_and_validate_dataset
from src.feature_extraction import build_feature_union_pipeline
from data.generate_dataset import generate_dataset


def train_and_evaluate(
    data_path: str = "data/emails.csv",
    model_output_path: str = "models/phishing_detector_model.joblib",
    metrics_output_path: str = "models/metrics.json",
    plot_output_path: str = "models/confusion_matrix.png",
    random_state: int = 42,
    model_type: str = "random_forest"
) -> Dict[str, Any]:
    """
    Train phishing detection pipeline, evaluate metrics, and save model artifacts.
    """
    # 1. Ensure dataset exists
    if not os.path.exists(data_path):
        print(f"Dataset not found at '{data_path}'. Generating default curated dataset...")
        os.makedirs(os.path.dirname(data_path) or ".", exist_ok=True)
        generate_dataset(data_path, seed=random_state)

    # 2. Load and validate data
    print(f"Loading and validating dataset from '{data_path}'...")
    df = load_and_validate_dataset(data_path)
    print(f"Loaded {len(df)} clean samples (Phishing: {sum(df['label'] == 1)}, Safe: {sum(df['label'] == 0)})")

    X = df["text"]
    y = df["label"].values

    # 3. Stratified Train / Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=random_state, stratify=y
    )
    print(f"Training set: {len(X_train)} samples | Testing set: {len(X_test)} samples")

    # 4. Define Feature Extractor and Model
    feature_pipeline = build_feature_union_pipeline()

    if model_type == "logistic_regression":
        classifier = LogisticRegression(
            C=1.5,
            max_iter=1000,
            random_state=random_state,
            class_weight="balanced"
        )
    elif model_type == "gradient_boosting":
        classifier = GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.1,
            max_depth=5,
            random_state=random_state
        )
    else:  # default: random_forest
        classifier = RandomForestClassifier(
            n_estimators=150,
            max_depth=25,
            min_samples_split=3,
            random_state=random_state,
            class_weight="balanced",
            n_jobs=-1
        )

    # Complete Scikit-Learn Pipeline
    full_pipeline = Pipeline([
        ('features', feature_pipeline),
        ('classifier', classifier)
    ])

    # 5. Cross-Validation on Training set
    print("Running 5-fold Stratified Cross-Validation on training set...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    cv_scores = cross_val_score(full_pipeline, X_train, y_train, cv=cv, scoring='f1')
    print(f"5-Fold Cross-Validation F1 Scores: {[round(s, 4) for s in cv_scores]}")
    print(f"Mean CV F1 Score: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

    # 6. Fit Pipeline on entire training split
    print("Training final model pipeline...")
    full_pipeline.fit(X_train, y_train)

    # 7. Evaluate on Unseen Test Split
    print("Evaluating model on unseen test set...")
    y_pred = full_pipeline.predict(X_test)
    y_prob = full_pipeline.predict_proba(X_test)[:, 1] if hasattr(full_pipeline, "predict_proba") else None

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_prob) if y_prob is not None else None
    cm = confusion_matrix(y_test, y_pred)
    report_dict = classification_report(y_test, y_pred, target_names=["Safe", "Phishing"], output_dict=True)
    report_text = classification_report(y_test, y_pred, target_names=["Safe", "Phishing"])

    print("\n" + "="*50)
    print("           MODEL EVALUATION SUMMARY")
    print("="*50)
    print(f"Accuracy:  {acc * 100:.2f}%")
    print(f"Precision: {prec * 100:.2f}%")
    print(f"Recall:    {rec * 100:.2f}%")
    print(f"F1-Score:  {f1 * 100:.2f}%")
    if roc_auc:
        print(f"ROC-AUC:   {roc_auc * 100:.2f}%")
    print("\nConfusion Matrix:")
    print(f" [[TN={cm[0,0]}  FP={cm[0,1]}],")
    print(f"  [FN={cm[1,0]}  TP={cm[1,1]}]]")
    print("\nClassification Report:\n", report_text)
    print("="*50 + "\n")

    # 8. Create and Save Confusion Matrix Plot
    os.makedirs(os.path.dirname(plot_output_path) or ".", exist_ok=True)
    plt.figure(figsize=(6, 5), dpi=300)
    
    # Custom annotations with counts and percentages
    group_counts = [f"{v:0.0f}" for v in cm.flatten()]
    group_percentages = [f"{v:.1%}" for v in cm.flatten() / np.sum(cm)]
    labels = [f"{v1}\n({v2})" for v1, v2 in zip(group_counts, group_percentages)]
    labels = np.asarray(labels).reshape(2, 2)
    
    sns.heatmap(
        cm,
        annot=labels,
        fmt="",
        cmap="Blues",
        cbar=True,
        xticklabels=["Predicted Safe", "Predicted Phishing"],
        yticklabels=["Actual Safe", "Actual Phishing"],
        linewidths=1.5,
        linecolor="#f0f2f6"
    )
    plt.title(f"Confusion Matrix (Test Accuracy: {acc*100:.1f}%)", fontsize=12, fontweight='bold', pad=12)
    plt.ylabel("True Category", fontsize=10, fontweight='bold')
    plt.xlabel("Model Prediction", fontsize=10, fontweight='bold')
    plt.tight_layout()
    plt.savefig(plot_output_path, dpi=300)
    plt.close()
    print(f"Confusion matrix plot saved to '{plot_output_path}'")

    # 9. Save Serialized Model Pipeline
    os.makedirs(os.path.dirname(model_output_path) or ".", exist_ok=True)
    joblib.dump(full_pipeline, model_output_path)
    print(f"Trained model pipeline serialized and saved to '{model_output_path}'")

    # 10. Save Metrics to JSON
    os.makedirs(os.path.dirname(metrics_output_path) or ".", exist_ok=True)
    metrics_data = {
        "model_type": model_type,
        "random_state": random_state,
        "dataset_samples": len(df),
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "cv_f1_mean": float(cv_scores.mean()),
        "cv_f1_std": float(cv_scores.std()),
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1_score": float(f1),
        "roc_auc": float(roc_auc) if roc_auc else None,
        "confusion_matrix": {
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1])
        },
        "classification_report": report_dict
    }

    with open(metrics_output_path, "w", encoding="utf-8") as f:
        json.dump(metrics_data, f, indent=4)
    print(f"Metrics saved to '{metrics_output_path}'")

    return metrics_data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Phishing Email Detection Model.")
    parser.add_argument("--data", type=str, default="data/emails.csv", help="Path to CSV dataset")
    parser.add_argument("--model_out", type=str, default="models/phishing_detector_model.joblib", help="Output path for serialized model")
    parser.add_argument("--metrics_out", type=str, default="models/metrics.json", help="Output path for evaluation metrics JSON")
    parser.add_argument("--plot_out", type=str, default="models/confusion_matrix.png", help="Output path for confusion matrix image")
    parser.add_argument("--model_type", type=str, default="random_forest", choices=["random_forest", "logistic_regression", "gradient_boosting"], help="Model algorithm")
    parser.add_argument("--random_state", type=int, default=42, help="Random seed for reproducibility")
    
    args = parser.parse_args()
    train_and_evaluate(
        data_path=args.data,
        model_output_path=args.model_out,
        metrics_output_path=args.metrics_out,
        plot_output_path=args.plot_out,
        random_state=args.random_state,
        model_type=args.model_type
    )
