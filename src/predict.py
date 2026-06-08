"""
=============================================================================
AI-Powered Car Price Prediction System
Module: predict.py
Description: Load saved artefacts and perform inference on new car records
=============================================================================
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from utils import load_model

# ── Default artefact paths ───────────────────────────────────────────────────
BASE_DIR   = os.path.join(os.path.dirname(__file__), "..")
MODEL_DIR  = os.path.join(BASE_DIR, "models")


# ─────────────────────────────────────────────────────────────────────────────
# LOAD ARTEFACTS
# ─────────────────────────────────────────────────────────────────────────────

def load_artifacts(model_dir: str = MODEL_DIR) -> tuple:
    """
    Load the best model, scaler, encoders, and metadata from disk.
    Returns: (model, scaler, encoders, metadata)
    """
    model    = load_model(os.path.join(model_dir, "best_model.pkl"))
    scaler   = load_model(os.path.join(model_dir, "scaler.pkl"))
    encoders = load_model(os.path.join(model_dir, "encoders.pkl"))
    metadata = load_model(os.path.join(model_dir, "metadata.pkl"))
    return model, scaler, encoders, metadata


# ─────────────────────────────────────────────────────────────────────────────
# PREPROCESS A SINGLE SAMPLE
# ─────────────────────────────────────────────────────────────────────────────

def preprocess_input(raw_input: dict, encoders: dict,
                     scaler, feature_cols: list,
                     current_year: int = 2024) -> np.ndarray:
    """
    Transform a raw user-input dictionary into a model-ready numpy array.

    Parameters
    ----------
    raw_input : dict  e.g. {"Car_Name": "swift", "Year": 2017,
                             "Present_Price": 6.87, "Driven_kms": 42000,
                             "Fuel_Type": "Petrol", "Selling_type": "Dealer",
                             "Transmission": "Manual", "Owner": 0}
    """
    df = pd.DataFrame([raw_input])

    # ── Feature engineering (must mirror preprocessing.py) ──────────────────
    df["car_age"]     = current_year - df["Year"]
    df["price_ratio"] = 1.0
    df["km_per_year"] = np.where(df["car_age"] > 0,
                                  df["Driven_kms"] / df["car_age"],
                                  df["Driven_kms"])
    df["depreciation"] = df["Present_Price"] - df.get("Selling_Price", 0)

    # ── Encode categorical columns ───────────────────────────────────────────
    for col, le in encoders.items():
        if col in df.columns:
            # Handle unseen labels gracefully
            known = set(le.classes_)
            df[col] = df[col].astype(str).apply(
                lambda x: x if x in known else le.classes_[0]
            )
            df[col] = le.transform(df[col])

    # ── Select & order features exactly as training ──────────────────────────
    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0        # fill any missing derived column with 0

    X = df[feature_cols].values

    # ── Scale ────────────────────────────────────────────────────────────────
    X_scaled = scaler.transform(X)
    return X_scaled


# ─────────────────────────────────────────────────────────────────────────────
# PREDICT
# ─────────────────────────────────────────────────────────────────────────────

def predict_price(raw_input: dict,
                  model=None, scaler=None,
                  encoders=None, metadata=None,
                  model_dir: str = MODEL_DIR) -> dict:
    """
    Main prediction function.

    If model / scaler / encoders / metadata are None they are loaded from disk.
    Returns a dict with 'predicted_price', 'confidence_range', and 'feature_importances'.
    """
    if any(v is None for v in [model, scaler, encoders, metadata]):
        model, scaler, encoders, metadata = load_artifacts(model_dir)

    feature_cols = metadata["feature_cols"]

    X = preprocess_input(raw_input, encoders, scaler, feature_cols)
    price = float(model.predict(X)[0])
    price = max(price, 0.0)   # prices can't be negative

    # ── Confidence range: ±10 % of prediction ───────────────────────────────
    margin = price * 0.10
    confidence_low  = round(max(price - margin, 0), 2)
    confidence_high = round(price + margin, 2)

    # ── Feature importances from metadata ───────────────────────────────────
    feature_importances = metadata.get("importances", {})

    return {
        "predicted_price":      round(price, 2),
        "confidence_low":       confidence_low,
        "confidence_high":      confidence_high,
        "feature_importances":  feature_importances,
        "model_used":           metadata.get("best_model_name", "Unknown"),
        "model_r2":             metadata.get("metrics", {}).get("R²", 0),
    }


# ─────────────────────────────────────────────────────────────────────────────
# QUICK CLI TEST
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    sample = {
        "Car_Name":     "swift",
        "Year":          2017,
        "Present_Price": 6.87,
        "Driven_kms":   42000,
        "Fuel_Type":    "Petrol",
        "Selling_type": "Dealer",
        "Transmission": "Manual",
        "Owner":         0,
    }

    result = predict_price(sample)
    print("\n" + "="*50)
    print("  PREDICTION RESULT")
    print("="*50)
    print(f"  Predicted Price  : ₹ {result['predicted_price']:.2f} Lakhs")
    print(f"  Confidence Range : ₹ {result['confidence_low']} – {result['confidence_high']} Lakhs")
    print(f"  Model Used       : {result['model_used']}  (R² = {result['model_r2']:.4f})")
    print("\n  Feature Importances:")
    for feat, imp in sorted(result["feature_importances"].items(),
                             key=lambda x: -x[1]):
        print(f"    {feat:<25} {imp:.4f}")
    print("="*50 + "\n")
