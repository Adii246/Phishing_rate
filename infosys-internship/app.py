"""
Simple Streamlit web app for real-time phishing URL detection.

This app:
- Loads the trained model and (optionally) scaler from the `models` directory.
- Uses the same feature-extraction logic as `src/data_prep.py`.
- Lets the user enter a URL and immediately see whether it is predicted as
  LEGITIMATE or PHISHING, along with the predicted probability.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.data_prep import extract_features


MODELS_DIR = Path("models")


@st.cache_resource
def load_model_and_scaler():
    """Load the trained model, optional scaler, and config."""
    model_path = MODELS_DIR / "best_model.pkl"
    scaler_path = MODELS_DIR / "scaler.pkl"
    config_path = MODELS_DIR / "model_config.json"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found at {model_path}. "
            "Please train the model first using src/train_model.py."
        )

    model = joblib.load(model_path)

    scaler = None
    if scaler_path.exists():
        scaler = joblib.load(scaler_path)

    if not config_path.exists():
        raise FileNotFoundError(
            f"Model config not found at {config_path}. "
            "Make sure training completed successfully."
        )

    config = pd.read_json(config_path, typ="series")
    feature_columns = list(config["feature_columns"])

    return model, scaler, feature_columns


def build_feature_row(url: str, feature_columns):
    """
    Convert a single URL into a DataFrame row matching the training features.
    """
    feature_dict = extract_features(url)

    # Ensure we only keep the columns used during training and in the right order
    row = {col: feature_dict.get(col, 0) for col in feature_columns}

    # Convert booleans to integers for consistency
    for key, value in row.items():
        if isinstance(value, bool):
            row[key] = int(value)

    return pd.DataFrame([row], columns=feature_columns)


def main():
    st.set_page_config(
        page_title="Phishing Website Detection",
        page_icon="🛡️",
        layout="centered",
    )

    st.title("🛡️ Phishing Website Detection System")
    st.markdown(
        """
        This system analyzes **URL-based features** (length, domain patterns,
        suspicious TLDs, entropy, and more) to classify websites as
        **Legitimate** or **Phishing**.

        Enter a URL below to see the prediction.
        """
    )

    # Load model once (cached)
    try:
        model, scaler, feature_columns = load_model_and_scaler()
    except Exception as exc:
        st.error(str(exc))
        st.stop()

    st.subheader("🔗 Check a URL")
    url_input = st.text_input(
        "Enter website URL",
        placeholder="e.g. https://www.example.com/login",
    )

    col_check, col_clear = st.columns([1, 1])
    with col_check:
        check_btn = st.button("Analyze URL", type="primary")
    with col_clear:
        clear_btn = st.button("Clear")

    if clear_btn:
        # Rerun without input; Streamlit will reset text_input default
        st.experimental_rerun()

    if check_btn:
        if not url_input.strip():
            st.warning("Please enter a URL to analyze.")
            return

        # Prepare features
        features_df = build_feature_row(url_input.strip(), feature_columns)

        # Apply scaler if available
        X = features_df
        if scaler is not None:
            X = pd.DataFrame(
                scaler.transform(features_df),
                columns=features_df.columns,
                index=features_df.index,
            )

        # Predict
        pred = model.predict(X)[0]
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X)[0, 1]  # probability of phishing
        else:
            proba = None

        label = "PHISHING" if pred == 1 else "LEGITIMATE"

        # Display results
        st.markdown("---")
        st.subheader("📊 Prediction Result")

        if pred == 1:
            st.error(f"Prediction: **{label}**")
        else:
            st.success(f"Prediction: **{label}**")

        if proba is not None:
            st.markdown(
                f"Estimated probability of **phishing**: "
                f"**{proba * 100:.2f}%**"
            )

        with st.expander("View extracted feature values"):
            st.dataframe(features_df.T, use_container_width=True)

    st.markdown("---")
    st.caption(
        "Note: This tool is for educational and assistance purposes only. "
        "Always exercise caution with unfamiliar links and websites."
    )


if __name__ == "__main__":
    main()

