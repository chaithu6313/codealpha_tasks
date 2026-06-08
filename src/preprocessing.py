"""
=============================================================================
AI-Powered Car Price Prediction System
Module: preprocessing.py
Description: Data cleaning, feature engineering, encoding & scaling pipeline
Author: Data Science Internship Project
=============================================================================
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# 1. DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_data(filepath: str) -> pd.DataFrame:
    """Load raw dataset from CSV file."""
    df = pd.read_csv(filepath)
    print(f"[INFO] Dataset loaded: {df.shape[0]} rows × {df.shape[1]} columns")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 2. DATA CLEANING
# ─────────────────────────────────────────────────────────────────────────────

def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove exact duplicate rows."""
    before = len(df)
    df = df.drop_duplicates()
    after = len(df)
    print(f"[INFO] Duplicates removed: {before - after} rows dropped.")
    return df.reset_index(drop=True)


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle missing values:
      - Numeric  → fill with median
      - Categorical → fill with mode
    """
    null_counts = df.isnull().sum()
    if null_counts.sum() == 0:
        print("[INFO] No missing values found.")
        return df

    for col in df.columns:
        if df[col].isnull().any():
            if df[col].dtype in [np.float64, np.int64]:
                df[col].fillna(df[col].median(), inplace=True)
                print(f"[INFO] '{col}' — filled nulls with median ({df[col].median():.2f})")
            else:
                df[col].fillna(df[col].mode()[0], inplace=True)
                print(f"[INFO] '{col}' — filled nulls with mode ({df[col].mode()[0]})")
    return df


def remove_outliers_iqr(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """
    Remove outliers using the IQR (Inter-Quartile Range) method.
    Rows where value is beyond [Q1 - 1.5*IQR, Q3 + 1.5*IQR] are dropped.
    """
    before = len(df)
    for col in columns:
        if col in df.columns:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR
            df = df[(df[col] >= lower) & (df[col] <= upper)]
    after = len(df)
    print(f"[INFO] Outlier removal: {before - after} rows dropped via IQR method.")
    return df.reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# 3. FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame, current_year: int = 2024) -> pd.DataFrame:
    """
    Create meaningful derived features:
      - car_age        : age of the car in years
      - price_ratio    : selling price as fraction of present (market) price
      - km_per_year    : average annual mileage
      - depreciation   : absolute price drop (present - selling)
    """
    df["car_age"] = current_year - df["Year"]

    # Guard against division-by-zero
    df["price_ratio"] = np.where(
        df["Present_Price"] > 0,
        df["Selling_Price"] / df["Present_Price"],
        0
    )

    df["km_per_year"] = np.where(
        df["car_age"] > 0,
        df["Driven_kms"] / df["car_age"],
        df["Driven_kms"]
    )

    df["depreciation"] = df["Present_Price"] - df["Selling_Price"]

    print("[INFO] Feature engineering complete — added: car_age, price_ratio, km_per_year, depreciation")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 4. ENCODING
# ─────────────────────────────────────────────────────────────────────────────

def encode_features(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Label-encode all object (categorical) columns.
    Returns the encoded DataFrame and a dict of fitted LabelEncoders
    (needed later to inverse-transform or to encode new user input).
    """
    encoders = {}
    cat_cols = df.select_dtypes(include="object").columns.tolist()

    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le
        print(f"[INFO] Encoded '{col}': {list(le.classes_)}")

    return df, encoders


# ─────────────────────────────────────────────────────────────────────────────
# 5. TRAIN / TEST SPLIT + SCALING
# ─────────────────────────────────────────────────────────────────────────────

def split_and_scale(
    df: pd.DataFrame,
    target: str = "Selling_Price",
    test_size: float = 0.2,
    random_state: int = 42
) -> tuple:
    """
    Split dataset into train/test sets and apply StandardScaler.
    Returns: X_train, X_test, y_train, y_test, scaler, feature_names
    """
    # Drop columns that leak target info or are not predictive
    drop_cols = [target, "Car_Name", "Year"]   # Year is captured by car_age
    feature_cols = [c for c in df.columns if c not in drop_cols]

    X = df[feature_cols]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    print(f"[INFO] Train size: {X_train_scaled.shape}, Test size: {X_test_scaled.shape}")
    print(f"[INFO] Features used: {feature_cols}")
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_cols


# ─────────────────────────────────────────────────────────────────────────────
# 6. MASTER PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def run_preprocessing_pipeline(filepath: str) -> tuple:
    """
    End-to-end preprocessing pipeline.
    Returns: X_train, X_test, y_train, y_test, scaler, encoders, feature_cols, df_clean
    """
    print("\n" + "="*60)
    print("  PREPROCESSING PIPELINE")
    print("="*60)

    df = load_data(filepath)
    df = remove_duplicates(df)
    df = handle_missing_values(df)
    df = engineer_features(df)
    df = remove_outliers_iqr(df, columns=["Selling_Price", "Driven_kms", "Present_Price"])
    df, encoders = encode_features(df)

    X_train, X_test, y_train, y_test, scaler, feature_cols = split_and_scale(df)

    print("\n[✓] Preprocessing pipeline complete.\n")
    return X_train, X_test, y_train, y_test, scaler, encoders, feature_cols, df
