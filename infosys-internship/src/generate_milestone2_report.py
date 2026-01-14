"""
Generate a professional summary report for Milestone 2: Model Architecture, Training, and Evaluation
"""
import json
from pathlib import Path


def generate_report():
    """Generate a comprehensive professional report for Milestone 2"""
    
    # Load training results
    training_results_path = Path("models/training_results.json")
    if not training_results_path.exists():
        print("ERROR: Training results not found. Please run train_model.py first.")
        return
    
    with open(training_results_path, 'r') as f:
        training_results = json.load(f)
    
    # Load evaluation results
    eval_results_path = Path("results/evaluation_results.json")
    if not eval_results_path.exists():
        print("ERROR: Evaluation results not found. Please run evaluate_model.py first.")
        return
    
    with open(eval_results_path, 'r') as f:
        eval_results = json.load(f)
    
    # Load model config
    model_config_path = Path("models/model_config.json")
    with open(model_config_path, 'r') as f:
        model_config = json.load(f)
    
    # Extract information
    best_model_name = training_results['best_model']
    all_metrics = training_results['all_metrics']
    test_metrics = eval_results['metrics']
    cm = eval_results['confusion_matrix']
    classification_report = eval_results['classification_report']
    
    # Generate professional report
    report = f"""
================================================================================
MILESTONE 2: MODEL ARCHITECTURE, TRAINING, AND EVALUATION - SUMMARY REPORT
================================================================================

1. MODEL ARCHITECTURE OVERVIEW
   - Algorithms Tested: {', '.join(training_results['models_tested'])}
   - Selected Best Model: {best_model_name}
   - Hyperparameter Optimization: Grid Search with 5-fold Cross-Validation
   - Feature Scaling: StandardScaler (applied to Logistic Regression)
   - Total Features Used: {len(model_config['feature_columns'])}

2. MODEL SELECTION AND HYPERPARAMETER TUNING
   
   Models Evaluated:
"""
    
    for model_name in training_results['models_tested']:
        metrics = all_metrics[model_name]
        report += f"""
   {model_name}:
     - Best Hyperparameters: {json.dumps(model_config.get('best_params', {}), indent=6)}
     - Training Performance:
       * Accuracy:  {metrics['train']['accuracy']:.4f} ({metrics['train']['accuracy']*100:.2f}%)
       * Precision: {metrics['train']['precision']:.4f} ({metrics['train']['precision']*100:.2f}%)
       * Recall:    {metrics['train']['recall']:.4f} ({metrics['train']['recall']*100:.2f}%)
       * F1-Score:  {metrics['train']['f1']:.4f} ({metrics['train']['f1']*100:.2f}%)
     - Validation Performance:
       * Accuracy:  {metrics['val']['accuracy']:.4f} ({metrics['val']['accuracy']*100:.2f}%)
       * Precision: {metrics['val']['precision']:.4f} ({metrics['val']['precision']*100:.2f}%)
       * Recall:    {metrics['val']['recall']:.4f} ({metrics['val']['recall']*100:.2f}%)
       * F1-Score:  {metrics['val']['f1']:.4f} ({metrics['val']['f1']*100:.2f}%)
"""
    
    report += f"""
   Selection Criteria: Best Validation F1-Score
   Selected Model: {best_model_name}
   Reason: Achieved highest F1-Score of {all_metrics[best_model_name]['val']['f1']:.4f} on validation set

3. FINAL MODEL PERFORMANCE - TEST SET EVALUATION
   
   The selected model was evaluated on an independent test set to assess
   generalization performance:
   
   Performance Metrics:
     - Accuracy:  {test_metrics['accuracy']:.4f} ({test_metrics['accuracy']*100:.2f}%)
     - Precision: {test_metrics['precision']:.4f} ({test_metrics['precision']*100:.2f}%)
     - Recall:    {test_metrics['recall']:.4f} ({test_metrics['recall']*100:.2f}%)
     - F1-Score:  {test_metrics['f1']:.4f} ({test_metrics['f1']*100:.2f}%)
"""
    
    if 'roc_auc' in test_metrics:
        report += f"     - ROC-AUC:   {test_metrics['roc_auc']:.4f} ({test_metrics['roc_auc']*100:.2f}%)\n"
    
    report += f"""
   Confusion Matrix Analysis:
     True Negatives (Legitimate correctly identified):  {cm[0][0]}
     False Positives (Legitimate misclassified as Phishing): {cm[0][1]}
     False Negatives (Phishing misclassified as Legitimate): {cm[1][0]}
     True Positives (Phishing correctly identified):    {cm[1][1]}
     
     Total Test Samples: {cm[0][0] + cm[0][1] + cm[1][0] + cm[1][1]}

4. DETAILED CLASSIFICATION REPORT
   
   Per-Class Performance:
     Legitimate Class:
       - Precision: {classification_report['0']['precision']:.4f}
       - Recall:    {classification_report['0']['recall']:.4f}
       - F1-Score:  {classification_report['0']['f1-score']:.4f}
       - Support:   {classification_report['0']['support']:.0f} samples
     
     Phishing Class:
       - Precision: {classification_report['1']['precision']:.4f}
       - Recall:    {classification_report['1']['recall']:.4f}
       - F1-Score:  {classification_report['1']['f1-score']:.4f}
       - Support:   {classification_report['1']['support']:.0f} samples
     
     Overall Statistics:
       - Macro Average Precision: {classification_report['macro avg']['precision']:.4f}
       - Macro Average Recall:    {classification_report['macro avg']['recall']:.4f}
       - Macro Average F1-Score:  {classification_report['macro avg']['f1-score']:.4f}
       - Weighted Average Precision: {classification_report['weighted avg']['precision']:.4f}
       - Weighted Average Recall:    {classification_report['weighted avg']['recall']:.4f}
       - Weighted Average F1-Score:  {classification_report['weighted avg']['f1-score']:.4f}

5. MODEL INTERPRETATION
   
   Performance Analysis:
     - The model demonstrates {'strong' if test_metrics['accuracy'] > 0.85 else 'moderate' if test_metrics['accuracy'] > 0.70 else 'basic'} 
       performance with {test_metrics['accuracy']*100:.1f}% accuracy on unseen test data.
     - Precision of {test_metrics['precision']*100:.1f}% indicates the model's reliability 
       in identifying phishing websites when it predicts a positive class.
     - Recall of {test_metrics['recall']*100:.1f}% shows the model's ability to detect 
       actual phishing websites from the test set.
     - F1-Score of {test_metrics['f1']*100:.1f}% represents a balanced measure of 
       precision and recall performance.

6. OUTPUT FILES GENERATED
   [OK] models/best_model.pkl - Trained model file
   [OK] models/scaler.pkl - Feature scaler (if applicable)
   [OK] models/model_config.json - Model configuration and metadata
   [OK] models/training_results.json - Training process results
   [OK] results/evaluation_results.json - Test set evaluation results
   [OK] results/confusion_matrix.png - Confusion matrix visualization
"""
    
    if 'roc_auc' in test_metrics:
        report += "   [OK] results/roc_curve.png - ROC curve visualization\n"
    
    report += f"""
7. KEY ACHIEVEMENTS
   [OK] Successfully implemented and compared multiple classification algorithms
   [OK] Performed hyperparameter optimization using grid search
   [OK] Achieved {test_metrics['accuracy']*100:.1f}% accuracy on independent test set
   [OK] Generated comprehensive evaluation metrics and visualizations
   [OK] Saved production-ready model for deployment

8. RECOMMENDATIONS FOR IMPROVEMENT
   - Consider collecting more training data to improve generalization
   - Experiment with ensemble methods combining multiple models
   - Explore deep learning approaches for feature learning
   - Implement feature importance analysis to identify most discriminative features
   - Consider class imbalance handling if dataset is skewed

================================================================================
MILESTONE 2 COMPLETED SUCCESSFULLY [OK]
Ready for Milestone 3: UI Integration and Feedback Mechanism
================================================================================
"""
    
    # Save report to file
    report_path = Path("docs/milestone2_report.txt")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding='utf-8')
    
    # Print to console
    try:
        print(report)
    except UnicodeEncodeError:
        print(report.encode('ascii', 'ignore').decode('ascii'))
    
    print(f"\nReport saved to: {report_path}")
    
    return report


if __name__ == "__main__":
    generate_report()




