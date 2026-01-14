import argparse
import math
import os
import re
from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np
import pandas as pd
import tldextract
from sklearn.model_selection import train_test_split


SUSPICIOUS_TLDS = {
    "zip",
    "xyz",
    "top",
    "tk",
    "gq",
    "ml",
    "cf",
    "cn",
    "ru",
    "work",
}


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def has_ip_in_domain(url: str) -> bool:
    # IPv4 dotted or decimal-coded. Quick heuristic; not exhaustive.
    ipv4_pattern = r"(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)"
    return re.search(ipv4_pattern, url) is not None


def shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = np.array(list(pd.Series(list(text)).value_counts()))
    probs = counts / counts.sum()
    return float(-np.sum(probs * np.log2(probs)))


def extract_features(url: str) -> dict:
    parts = tldextract.extract(url)
    domain = parts.domain or ""
    suffix = parts.suffix or ""
    subdomain = parts.subdomain or ""
    parsed_host = ".".join(filter(None, [subdomain, domain, suffix]))
    path = ""
    query = ""
    # lightweight split for path/query without full URL parse (works for most cases)
    path_start = url.find(parsed_host)
    if path_start != -1:
        path_query = url[path_start + len(parsed_host) :]
        if "?" in path_query:
            path, query = path_query.split("?", 1)
        else:
            path = path_query

    features = {
        "url_length": len(url),
        "hostname_length": len(parsed_host),
        "path_length": len(path),
        "num_digits": sum(c.isdigit() for c in url),
        "num_hyphens": url.count("-"),
        "num_at": url.count("@"),
        "num_dots": url.count("."),
        "num_subdirs": url.count("/"),
        "has_https": url.lower().startswith("https"),
        "has_ip": has_ip_in_domain(url),
        "suspicious_tld": suffix.lower() in SUSPICIOUS_TLDS,
        "path_entropy": shannon_entropy(path),
        "query_entropy": shannon_entropy(query),
        "contains_login": "login" in url.lower(),
        "contains_verify": "verify" in url.lower(),
    }
    return features


def load_datasets(paths: Iterable[Path]) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"Dataset not found: {p}")
        df = pd.read_csv(p)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    # Expect columns: url, label (1 phishing, 0 legit)
    df = df.copy()
    df = df.rename(columns={col: col.lower().strip() for col in df.columns})
    required = {"url", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    df["url"] = df["url"].astype(str).str.strip()
    df = df.dropna(subset=["url", "label"])
    df = df.drop_duplicates(subset=["url"])
    df = df[df["url"].str.len() > 0]
    df["label"] = df["label"].astype(int)
    df = df[df["label"].isin([0, 1])]
    return df.reset_index(drop=True)


def add_feature_columns(df: pd.DataFrame) -> pd.DataFrame:
    feature_dicts = df["url"].apply(extract_features)
    feature_df = pd.DataFrame(list(feature_dicts))
    return pd.concat([df.reset_index(drop=True), feature_df], axis=1)


def split_dataset(
    df: pd.DataFrame, test_size: float = 0.15, val_size: float = 0.15, seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df, temp_df = train_test_split(
        df, test_size=test_size + val_size, stratify=df["label"], random_state=seed
    )
    relative_val_size = val_size / (test_size + val_size)
    val_df, test_df = train_test_split(
        temp_df, test_size=1 - relative_val_size, stratify=temp_df["label"], random_state=seed
    )
    return train_df, val_df, test_df


def save_splits(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, out_dir: Path) -> None:
    ensure_dir(out_dir)
    train_df.to_csv(out_dir / "train.csv", index=False)
    val_df.to_csv(out_dir / "val.csv", index=False)
    test_df.to_csv(out_dir / "test.csv", index=False)


def process_datasets(input_paths: List[Path], processed_dir: Path) -> None:
    raw_df = load_datasets(input_paths)
    cleaned = clean_dataframe(raw_df)
    with_features = add_feature_columns(cleaned)
    train_df, val_df, test_df = split_dataset(with_features)
    save_splits(train_df, val_df, test_df, processed_dir)
    print(
        f"Saved processed splits to {processed_dir}. "
        f"Counts -> train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess phishing/legit URL datasets.")
    parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        help="One or more CSV files with columns: url, label (1=phish, 0=legit).",
    )
    parser.add_argument(
        "--out",
        default="data/processed",
        help="Output directory for processed CSVs (train/val/test).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_paths = [Path(p) for p in args.input]
    processed_dir = Path(args.out)
    process_datasets(input_paths, processed_dir)


if __name__ == "__main__":
    main()

