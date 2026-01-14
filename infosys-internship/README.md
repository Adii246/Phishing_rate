# Phishing URL Detection - Milestone 1 (Data Collection & Preprocessing)

This milestone sets up data ingestion and preprocessing for the phishing URL classifier.

## Prerequisites
- Python 3.10+
- Install dependencies:
  ```
  pip install -r requirements.txt
  ```

## Expected raw data format
CSV with columns:
- `url`: the website URL string
- `label`: 1 for phishing, 0 for legitimate

Place raw CSVs under `data/raw/` (or anywhere) and pass their paths to the script.

## Run preprocessing
```
python src/data_prep.py --input data/raw/phish.csv data/raw/legit.csv --out data/processed
```
Outputs:
- `data/processed/train.csv`
- `data/processed/val.csv`
- `data/processed/test.csv`

## What the script does
- Loads one or more CSVs, cleans missing/duplicate URLs, keeps labels 0/1.
- Engineers lexical features (lengths, special char counts, entropy, HTTPS flag, suspicious TLD flag, IP-in-host, keyword flags).
- Stratified split into train/val/test.

## Next milestones
- Modeling/training on the engineered features.
- Streamlit UI for URL scoring.

