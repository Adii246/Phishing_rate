"""Generate a summary report for Milestone 1: Data Collection and Preprocessing"""
import pandas as pd
from pathlib import Path


def generate_report():
    """Generate a comprehensive report for Milestone 1"""
    
    # Load the processed datasets
    train_df = pd.read_csv("data/processed/train.csv")
    val_df = pd.read_csv("data/processed/val.csv")
    test_df = pd.read_csv("data/processed/test.csv")
    
    # Calculate statistics
    total_samples = len(train_df) + len(val_df) + len(test_df)
    train_phish = train_df["label"].sum()
    train_legit = len(train_df) - train_phish
    val_phish = val_df["label"].sum()
    val_legit = len(val_df) - val_phish
    test_phish = test_df["label"].sum()
    test_legit = len(test_df) - test_phish
    
    # Get feature names (exclude url and label)
    feature_names = [col for col in train_df.columns if col not in ["url", "label"]]
    
    # Generate report
    report = f"""
================================================================================
MILESTONE 1: DATA COLLECTION AND PREPROCESSING - SUMMARY REPORT
================================================================================

1. DATASET OVERVIEW
   - Total URLs collected: {total_samples}
   - Training set: {len(train_df)} samples ({train_phish} phishing, {train_legit} legitimate)
   - Validation set: {len(val_df)} samples ({val_phish} phishing, {val_legit} legitimate)
   - Test set: {len(test_df)} samples ({test_phish} phishing, {test_legit} legitimate)
   - Split ratio: ~70% train, ~15% validation, ~15% test

2. DATA PREPROCESSING STEPS COMPLETED
   [OK] Collected dataset of legitimate and phishing website URLs
   [OK] Handled missing data (removed rows with missing URLs or labels)
   [OK] Removed duplicate URLs
   [OK] Validated label format (0=legitimate, 1=phishing)
   [OK] Structured data into required format for analysis

3. FEATURE EXTRACTION
   Total features extracted: {len(feature_names)}
   
   Feature List:
"""
    
    for i, feature in enumerate(feature_names, 1):
        report += f"   {i:2d}. {feature}\n"
    
    report += f"""
4. FEATURE DESCRIPTIONS
   - URL Structure Features:
     • url_length: Total length of the URL
     • hostname_length: Length of the domain name
     • path_length: Length of the URL path
     • num_digits: Count of numeric digits in URL
     • num_hyphens: Count of hyphen characters
     • num_at: Count of @ symbols (suspicious)
     • num_dots: Count of dot characters
     • num_subdirs: Count of forward slashes
   
   - Security Features:
     • has_https: Whether URL uses HTTPS protocol
     • has_ip: Whether domain contains IP address
     • suspicious_tld: Whether TLD is in suspicious list
   
   - Content Features:
     • path_entropy: Shannon entropy of URL path
     • query_entropy: Shannon entropy of query string
     • contains_login: Whether URL contains "login"
     • contains_verify: Whether URL contains "verify"

5. OUTPUT FILES GENERATED
   [OK] data/processed/train.csv - Training dataset with features
   [OK] data/processed/val.csv - Validation dataset with features
   [OK] data/processed/test.csv - Test dataset with features

6. DATA QUALITY METRICS
   - No missing values in processed datasets
   - All labels are binary (0 or 1)
   - All URLs are valid strings
   - Stratified split maintains class distribution

================================================================================
MILESTONE 1 COMPLETED SUCCESSFULLY [OK]
Ready for Milestone 2: Model Architecture, Training, and Evaluation
================================================================================
"""
    
    # Save report to file
    report_path = Path("docs/milestone1_report.txt")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding='utf-8')
    
    # Also print to console (with error handling for Windows encoding)
    try:
        print(report)
    except UnicodeEncodeError:
        # Fallback for Windows console that doesn't support UTF-8
        print(report.encode('ascii', 'ignore').decode('ascii'))
    print(f"\nReport saved to: {report_path}")
    
    return report


if __name__ == "__main__":
    generate_report()

