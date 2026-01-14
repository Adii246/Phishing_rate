"""
Milestone 2: Model Architecture, Training, and Evaluation
This script trains multiple classification models and selects the best one.
"""
import argparse
import json
from pathlib import Path
from typing import Dict, Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler


def load_data(train_path: Path, val_path: Path) -> tuple:
    """Load training and validation datasets"""
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    
    # Separate features and labels
    feature_cols = [col for col in train_df.columns if col not in ["url", "label"]]
    
    X_train = train_df[feature_cols]
    y_train = train_df["label"]
    X_val = val_df[feature_cols]
    y_val = val_df["label"]
    
    return X_train, y_train, X_val, y_val, feature_cols


def scale_features(X_train: pd.DataFrame, X_val: pd.DataFrame) -> tuple:
    """Scale features using StandardScaler"""
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index
    )
    X_val_scaled = pd.DataFrame(
        scaler.transform(X_val),
        columns=X_val.columns,
        index=X_val.index
    )
    return X_train_scaled, X_val_scaled, scaler


def train_logistic_regression(
    X_train: pd.DataFrame, y_train: pd.Series, X_val: pd.DataFrame, y_val: pd.Series
) -> Dict[str, Any]:
    """Train and evaluate Logistic Regression model"""
    print("\n" + "="*70)
    print("Training Logistic Regression Model...")
    print("="*70)
    
    # Hyperparameter tuning
    param_grid = {
        'C': [0.1, 1.0, 10.0, 100.0],
        'penalty': ['l1', 'l2'],
        'solver': ['liblinear', 'saga']
    }
    
    lr_base = LogisticRegression(random_state=42, max_iter=1000)
    grid_search = GridSearchCV(
        lr_base, param_grid, cv=5, scoring='f1', n_jobs=-1, verbose=1
    )
    grid_search.fit(X_train, y_train)
    
    best_model = grid_search.best_estimator_
    best_params = grid_search.best_params_
    
    # Predictions
    y_train_pred = best_model.predict(X_train)
    y_val_pred = best_model.predict(X_val)
    
    # Metrics
    train_metrics = {
        'accuracy': accuracy_score(y_train, y_train_pred),
        'precision': precision_score(y_train, y_train_pred),
        'recall': recall_score(y_train, y_train_pred),
        'f1': f1_score(y_train, y_train_pred)
    }
    
    val_metrics = {
        'accuracy': accuracy_score(y_val, y_val_pred),
        'precision': precision_score(y_val, y_val_pred),
        'recall': recall_score(y_val, y_val_pred),
        'f1': f1_score(y_val, y_val_pred)
    }
    
    print(f"\nBest Parameters: {best_params}")
    print(f"\nTraining Metrics:")
    print(f"  Accuracy:  {train_metrics['accuracy']:.4f}")
    print(f"  Precision: {train_metrics['precision']:.4f}")
    print(f"  Recall:    {train_metrics['recall']:.4f}")
    print(f"  F1-Score:  {train_metrics['f1']:.4f}")
    print(f"\nValidation Metrics:")
    print(f"  Accuracy:  {val_metrics['accuracy']:.4f}")
    print(f"  Precision: {val_metrics['precision']:.4f}")
    print(f"  Recall:    {val_metrics['recall']:.4f}")
    print(f"  F1-Score:  {val_metrics['f1']:.4f}")
    
    return {
        'model': best_model,
        'model_name': 'Logistic Regression',
        'best_params': best_params,
        'train_metrics': train_metrics,
        'val_metrics': val_metrics,
        'y_val_pred': y_val_pred
    }


def train_random_forest(
    X_train: pd.DataFrame, y_train: pd.Series, X_val: pd.DataFrame, y_val: pd.Series
) -> Dict[str, Any]:
    """Train and evaluate Random Forest model"""
    print("\n" + "="*70)
    print("Training Random Forest Model...")
    print("="*70)
    
    # Hyperparameter tuning
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [5, 10, 20, None],
        'min_samples_split': [2, 5, 10]
    }
    
    rf_base = RandomForestClassifier(random_state=42, n_jobs=-1)
    grid_search = GridSearchCV(
        rf_base, param_grid, cv=5, scoring='f1', n_jobs=-1, verbose=1
    )
    grid_search.fit(X_train, y_train)
    
    best_model = grid_search.best_estimator_
    best_params = grid_search.best_params_
    
    # Predictions
    y_train_pred = best_model.predict(X_train)
    y_val_pred = best_model.predict(X_val)
    
    # Metrics
    train_metrics = {
        'accuracy': accuracy_score(y_train, y_train_pred),
        'precision': precision_score(y_train, y_train_pred),
        'recall': recall_score(y_train, y_train_pred),
        'f1': f1_score(y_train, y_train_pred)
    }
    
    val_metrics = {
        'accuracy': accuracy_score(y_val, y_val_pred),
        'precision': precision_score(y_val, y_val_pred),
        'recall': recall_score(y_val, y_val_pred),
        'f1': f1_score(y_val, y_val_pred)
    }
    
    print(f"\nBest Parameters: {best_params}")
    print(f"\nTraining Metrics:")
    print(f"  Accuracy:  {train_metrics['accuracy']:.4f}")
    print(f"  Precision: {train_metrics['precision']:.4f}")
    print(f"  Recall:    {train_metrics['recall']:.4f}")
    print(f"  F1-Score:  {train_metrics['f1']:.4f}")
    print(f"\nValidation Metrics:")
    print(f"  Accuracy:  {val_metrics['accuracy']:.4f}")
    print(f"  Precision: {val_metrics['precision']:.4f}")
    print(f"  Recall:    {val_metrics['recall']:.4f}")
    print(f"  F1-Score:  {val_metrics['f1']:.4f}")
    
    return {
        'model': best_model,
        'model_name': 'Random Forest',
        'best_params': best_params,
        'train_metrics': train_metrics,
        'val_metrics': val_metrics,
        'y_val_pred': y_val_pred
    }


def select_best_model(results: list) -> Dict[str, Any]:
    """Select the best model based on validation F1-score"""
    best_result = max(results, key=lambda x: x['val_metrics']['f1'])
    print("\n" + "="*70)
    print(f"BEST MODEL SELECTED: {best_result['model_name']}")
    print(f"Validation F1-Score: {best_result['val_metrics']['f1']:.4f}")
    print("="*70)
    return best_result


def save_model(model_result: Dict[str, Any], scaler: Any, feature_cols: list, output_dir: Path):
    """Save the best model and related artifacts"""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save model
    model_path = output_dir / "best_model.pkl"
    joblib.dump(model_result['model'], model_path)
    print(f"\nModel saved to: {model_path}")
    
    # Save scaler
    scaler_path = output_dir / "scaler.pkl"
    joblib.dump(scaler, scaler_path)
    print(f"Scaler saved to: {scaler_path}")
    
    # Save feature columns
    feature_config = {
        'feature_columns': feature_cols,
        'model_name': model_result['model_name'],
        'best_params': model_result['best_params'],
        'train_metrics': model_result['train_metrics'],
        'val_metrics': model_result['val_metrics']
    }
    config_path = output_dir / "model_config.json"
    with open(config_path, 'w') as f:
        json.dump(feature_config, f, indent=2)
    print(f"Model config saved to: {config_path}")


def main():
    parser = argparse.ArgumentParser(description="Train phishing detection models")
    parser.add_argument(
        "--train", default="data/processed/train.csv",
        help="Path to training dataset"
    )
    parser.add_argument(
        "--val", default="data/processed/val.csv",
        help="Path to validation dataset"
    )
    parser.add_argument(
        "--output", default="models",
        help="Output directory for saved models"
    )
    args = parser.parse_args()
    
    # Load data
    print("Loading datasets...")
    X_train, y_train, X_val, y_val, feature_cols = load_data(
        Path(args.train), Path(args.val)
    )
    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Features: {len(feature_cols)}")
    
    # Scale features
    print("\nScaling features...")
    X_train_scaled, X_val_scaled, scaler = scale_features(X_train, X_val)
    
    # Train models
    results = []
    
    # Logistic Regression
    lr_result = train_logistic_regression(X_train_scaled, y_train, X_val_scaled, y_val)
    results.append(lr_result)
    
    # Random Forest
    rf_result = train_random_forest(X_train, y_train, X_val, y_val)
    results.append(rf_result)
    
    # Select best model
    best_model_result = select_best_model(results)
    
    # Save best model
    if best_model_result['model_name'] == 'Logistic Regression':
        final_scaler = scaler
        final_X_train = X_train_scaled
    else:
        final_scaler = None
        final_X_train = X_train
    
    save_model(best_model_result, final_scaler, feature_cols, Path(args.output))
    
    # Save all results for comparison
    all_results = {
        'models_tested': [r['model_name'] for r in results],
        'best_model': best_model_result['model_name'],
        'all_metrics': {
            r['model_name']: {
                'train': r['train_metrics'],
                'val': r['val_metrics']
            } for r in results
        }
    }
    
    results_path = Path(args.output) / "training_results.json"
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nAll training results saved to: {results_path}")


if __name__ == "__main__":
    main()




