"""
Milestone 2: Model Evaluation on Test Set
This script evaluates the trained model on the test dataset and generates comprehensive metrics.
"""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
    roc_auc_score
)


def load_model_and_data(model_dir: Path, test_path: Path):
    """Load trained model, scaler, and test data"""
    # Load model
    model_path = model_dir / "best_model.pkl"
    model = joblib.load(model_path)
    print(f"Loaded model from: {model_path}")
    
    # Load scaler (if exists)
    scaler_path = model_dir / "scaler.pkl"
    scaler = None
    if scaler_path.exists():
        scaler = joblib.load(scaler_path)
        print(f"Loaded scaler from: {scaler_path}")
    
    # Load config
    config_path = model_dir / "model_config.json"
    with open(config_path, 'r') as f:
        config = json.load(f)
    feature_cols = config['feature_columns']
    
    # Load test data
    test_df = pd.read_csv(test_path)
    X_test = test_df[feature_cols]
    y_test = test_df["label"]
    
    # Scale if needed
    if scaler is not None:
        X_test = pd.DataFrame(
            scaler.transform(X_test),
            columns=X_test.columns,
            index=X_test.index
        )
    
    return model, X_test, y_test, config


def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series):
    """Evaluate model and return comprehensive metrics"""
    # Predictions
    y_pred = model.predict(X_test)
    
    # Probability predictions (for ROC curve)
    if hasattr(model, 'predict_proba'):
        y_pred_proba = model.predict_proba(X_test)[:, 1]
    else:
        y_pred_proba = None
    
    # Calculate metrics
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1': f1_score(y_test, y_pred, zero_division=0),
    }
    
    # ROC AUC if probabilities available
    if y_pred_proba is not None:
        metrics['roc_auc'] = roc_auc_score(y_test, y_pred_proba)
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    # Classification report
    report = classification_report(y_test, y_pred, output_dict=True)
    
    return {
        'metrics': metrics,
        'confusion_matrix': cm.tolist(),
        'classification_report': report,
        'y_pred': y_pred.tolist(),
        'y_pred_proba': y_pred_proba.tolist() if y_pred_proba is not None else None
    }


def plot_confusion_matrix(cm: np.ndarray, output_path: Path):
    """Plot and save confusion matrix"""
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=['Legitimate', 'Phishing'],
        yticklabels=['Legitimate', 'Phishing']
    )
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Confusion matrix saved to: {output_path}")


def plot_roc_curve(y_test: pd.Series, y_pred_proba: list, output_path: Path):
    """Plot and save ROC curve"""
    fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('Receiver Operating Characteristic (ROC) Curve', fontsize=16, fontweight='bold')
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"ROC curve saved to: {output_path}")


def print_evaluation_results(results: dict):
    """Print evaluation results in a formatted way"""
    print("\n" + "="*70)
    print("MODEL EVALUATION RESULTS - TEST SET")
    print("="*70)
    
    metrics = results['metrics']
    print("\nPerformance Metrics:")
    print(f"  Accuracy:  {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f"  Precision: {metrics['precision']:.4f} ({metrics['precision']*100:.2f}%)")
    print(f"  Recall:    {metrics['recall']:.4f} ({metrics['recall']*100:.2f}%)")
    print(f"  F1-Score:  {metrics['f1']:.4f} ({metrics['f1']*100:.2f}%)")
    
    if 'roc_auc' in metrics:
        print(f"  ROC-AUC:   {metrics['roc_auc']:.4f} ({metrics['roc_auc']*100:.2f}%)")
    
    print("\nConfusion Matrix:")
    cm = np.array(results['confusion_matrix'])
    print(f"                Predicted")
    print(f"              Legit  Phish")
    print(f"Actual Legit   {cm[0][0]:4d}   {cm[0][1]:4d}")
    print(f"       Phish   {cm[1][0]:4d}   {cm[1][1]:4d}")
    
    print("\nClassification Report:")
    report = results['classification_report']
    print(f"              Precision  Recall  F1-Score  Support")
    print(f"Legitimate      {report['0']['precision']:.4f}   {report['0']['recall']:.4f}   {report['0']['f1-score']:.4f}     {report['0']['support']:.0f}")
    print(f"Phishing        {report['1']['precision']:.4f}   {report['1']['recall']:.4f}   {report['1']['f1-score']:.4f}     {report['1']['support']:.0f}")
    print(f"Accuracy                            {report['accuracy']:.4f}     {report['macro avg']['support']:.0f}")
    print(f"Macro Avg       {report['macro avg']['precision']:.4f}   {report['macro avg']['recall']:.4f}   {report['macro avg']['f1-score']:.4f}     {report['macro avg']['support']:.0f}")
    print(f"Weighted Avg    {report['weighted avg']['precision']:.4f}   {report['weighted avg']['recall']:.4f}   {report['weighted avg']['f1-score']:.4f}     {report['weighted avg']['support']:.0f}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained phishing detection model")
    parser.add_argument(
        "--model_dir", default="models",
        help="Directory containing trained model"
    )
    parser.add_argument(
        "--test", default="data/processed/test.csv",
        help="Path to test dataset"
    )
    parser.add_argument(
        "--output", default="results",
        help="Output directory for evaluation results"
    )
    args = parser.parse_args()
    
    model_dir = Path(args.model_dir)
    test_path = Path(args.test)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load model and data
    print("Loading model and test data...")
    model, X_test, y_test, config = load_model_and_data(model_dir, test_path)
    print(f"Test samples: {len(X_test)}")
    
    # Evaluate model
    print("\nEvaluating model...")
    results = evaluate_model(model, X_test, y_test)
    
    # Print results
    print_evaluation_results(results)
    
    # Save results
    results_path = output_dir / "evaluation_results.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nEvaluation results saved to: {results_path}")
    
    # Generate visualizations
    if results['y_pred_proba'] is not None:
        plot_roc_curve(y_test, results['y_pred_proba'], output_dir / "roc_curve.png")
    
    plot_confusion_matrix(
        np.array(results['confusion_matrix']),
        output_dir / "confusion_matrix.png"
    )
    
    print("\n" + "="*70)
    print("EVALUATION COMPLETE")
    print("="*70)


if __name__ == "__main__":
    main()




