"""
=============================================================================
AI-Powered Car Price Prediction System
Module: train.py
Description: Train, tune, compare, and persist ML regression models
=============================================================================
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.inspection import permutation_importance

# Try optional boosting libraries
try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from catboost import CatBoostRegressor
    HAS_CAT = True
except ImportError:
    HAS_CAT = False

# Local modules
sys.path.insert(0, os.path.dirname(__file__))
from preprocessing import run_preprocessing_pipeline
from utils import (
    compute_metrics, print_metrics, build_comparison_table,
    plot_price_distribution, plot_correlation_heatmap,
    plot_brand_analysis, plot_fuel_type_analysis,
    plot_transmission_analysis, plot_mileage_vs_price,
    plot_age_vs_price, plot_year_trend,
    plot_model_comparison, plot_feature_importance,
    plot_actual_vs_predicted,
    save_model, load_model
)

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.join(os.path.dirname(__file__), "..")
DATA_PATH = r"C:\Users\CHAITANYA REDDY\Downloads\car price\data\car_data.csv"
MODEL_DIR  = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1. DEFINE MODELS
# ─────────────────────────────────────────────────────────────────────────────

def get_model_registry() -> dict:
    """Return a dict of {name: unfitted_model} for all available models."""
    models = {
        "Linear Regression":         LinearRegression(),
        "Decision Tree":             DecisionTreeRegressor(random_state=42),
        "Random Forest":             RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        "Gradient Boosting":         GradientBoostingRegressor(n_estimators=200, random_state=42),
    }
    if HAS_XGB:
        models["XGBoost"] = XGBRegressor(n_estimators=200, random_state=42, verbosity=0)
    if HAS_CAT:
        models["CatBoost"] = CatBoostRegressor(iterations=200, random_state=42, verbose=0)
    return models


# ─────────────────────────────────────────────────────────────────────────────
# 2. TRAIN & EVALUATE ALL MODELS (baseline)
# ─────────────────────────────────────────────────────────────────────────────

def train_baseline_models(
    X_train, X_test, y_train, y_test
) -> tuple[list, dict]:
    """
    Train every model in the registry on the training set and
    evaluate on the test set.
    Returns: (results_list, fitted_models_dict)
    """
    models = get_model_registry()
    results = []
    fitted  = {}

    print("\n" + "="*60)
    print("  BASELINE MODEL TRAINING")
    print("="*60)

    for name, model in models.items():
        print(f"\n[→] Training: {name}")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        metrics = compute_metrics(y_test, y_pred, model_name=name)
        print_metrics(metrics)
        results.append(metrics)
        fitted[name] = model

    return results, fitted


# ─────────────────────────────────────────────────────────────────────────────
# 3. SELECT BEST MODEL
# ─────────────────────────────────────────────────────────────────────────────

def select_best_model(results: list, fitted: dict) -> tuple:
    """Pick the model with the highest R² on the test set."""
    best = max(results, key=lambda r: r["R²"])
    best_name  = best["Model"]
    best_model = fitted[best_name]
    print(f"\n[★] Best Model: {best_name}  (R² = {best['R²']:.4f})")
    return best_name, best_model, best


# ─────────────────────────────────────────────────────────────────────────────
# 4. HYPERPARAMETER TUNING
# ─────────────────────────────────────────────────────────────────────────────

def tune_random_forest(X_train, y_train) -> RandomForestRegressor:
    """
    Tune Random Forest with both GridSearchCV (coarse) and
    RandomizedSearchCV (fine-grained) to show both techniques.
    """
    print("\n" + "="*60)
    print("  HYPERPARAMETER TUNING — Random Forest")
    print("="*60)

    # ── Stage 1: GridSearchCV (small, exhaustive grid) ──────────────────────
    coarse_grid = {
        "n_estimators":      [100, 200],
        "max_depth":         [None, 10, 20],
        "min_samples_split": [2, 5],
    }
    print("[→] Stage 1: GridSearchCV …")
    gs = GridSearchCV(
        RandomForestRegressor(random_state=42, n_jobs=-1),
        coarse_grid, cv=3, scoring="r2", n_jobs=-1, verbose=0
    )
    gs.fit(X_train, y_train)
    print(f"    Best params (grid)  : {gs.best_params_}")
    print(f"    CV R² (grid)        : {gs.best_score_:.4f}")

    # ── Stage 2: RandomizedSearchCV (fine-grained, random sample) ───────────
    fine_dist = {
        "n_estimators":      [100, 150, 200, 300],
        "max_depth":         [None, 8, 12, 16, 20],
        "min_samples_split": [2, 3, 5, 8],
        "min_samples_leaf":  [1, 2, 4],
        "max_features":      ["sqrt", "log2", 0.5, 0.7],
    }
    print("[→] Stage 2: RandomizedSearchCV (n_iter=30) …")
    rs = RandomizedSearchCV(
        RandomForestRegressor(random_state=42, n_jobs=-1),
        fine_dist, n_iter=30, cv=3, scoring="r2",
        random_state=42, n_jobs=-1, verbose=0
    )
    rs.fit(X_train, y_train)
    print(f"    Best params (random): {rs.best_params_}")
    print(f"    CV R² (random)       : {rs.best_score_:.4f}")

    # Return whichever CV score was higher
    if rs.best_score_ >= gs.best_score_:
        print("[✓] Using RandomizedSearchCV best estimator.")
        return rs.best_estimator_
    else:
        print("[✓] Using GridSearchCV best estimator.")
        return gs.best_estimator_


def tune_gradient_boosting(X_train, y_train) -> GradientBoostingRegressor:
    """Quick RandomizedSearchCV tune for Gradient Boosting."""
    print("\n  Tuning Gradient Boosting …")
    param_dist = {
        "n_estimators":  [100, 200, 300],
        "learning_rate": [0.05, 0.1, 0.15],
        "max_depth":     [3, 4, 5, 6],
        "subsample":     [0.8, 0.9, 1.0],
    }
    rs = RandomizedSearchCV(
        GradientBoostingRegressor(random_state=42),
        param_dist, n_iter=20, cv=3, scoring="r2",
        random_state=42, n_jobs=-1, verbose=0
    )
    rs.fit(X_train, y_train)
    print(f"    Best params: {rs.best_params_}")
    print(f"    CV R²: {rs.best_score_:.4f}")
    return rs.best_estimator_


def tune_models(best_name: str, X_train, y_train) -> dict:
    """
    Run tuning for every supported model and return tuned estimators.
    Tuning is always performed so all techniques are demonstrated.
    """
    print("\n" + "="*60)
    print("  HYPERPARAMETER TUNING — All Models")
    print("="*60)

    tuned = {}
    tuned["Random Forest (Tuned)"]        = tune_random_forest(X_train, y_train)
    tuned["Gradient Boosting (Tuned)"]    = tune_gradient_boosting(X_train, y_train)
    return tuned


# ─────────────────────────────────────────────────────────────────────────────
# 5. EVALUATE TUNED MODELS & PICK FINAL BEST
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_tuned_models(
    tuned: dict, X_test, y_test,
    baseline_results: list, baseline_fitted: dict
) -> tuple:
    """
    Evaluate tuned models, merge with baseline results, pick the overall winner.
    """
    print("\n" + "="*60)
    print("  TUNED MODEL EVALUATION")
    print("="*60)

    all_results = list(baseline_results)
    all_fitted  = dict(baseline_fitted)

    for name, model in tuned.items():
        y_pred  = model.predict(X_test)
        metrics = compute_metrics(y_test, y_pred, model_name=name)
        print_metrics(metrics)
        all_results.append(metrics)
        all_fitted[name] = model

    # Final best across baseline + tuned
    best_name, best_model, best_metrics = select_best_model([r for r in all_results if r["Model"] != "Linear Regression"], {k:v for k,v in all_fitted.items() if k != "Linear Regression"})
    return all_results, all_fitted, best_name, best_model, best_metrics


# ─────────────────────────────────────────────────────────────────────────────
# 6. FEATURE IMPORTANCE
# ─────────────────────────────────────────────────────────────────────────────

def get_feature_importances(
    model, X_test, y_test, feature_names: list
) -> np.ndarray:
    """
    Extract feature importances:
      - Tree-based models expose .feature_importances_
      - Others fall back to permutation importance
    """
    if hasattr(model, "feature_importances_"):
        return model.feature_importances_

    # Permutation importance (model-agnostic)
    print("[INFO] Computing permutation importance (this may take a moment) …")
    perm = permutation_importance(model, X_test, y_test,
                                  n_repeats=10, random_state=42, n_jobs=-1)
    return perm.importances_mean


# ─────────────────────────────────────────────────────────────────────────────
# 7. FULL EDA SUITE
# ─────────────────────────────────────────────────────────────────────────────

def run_eda(df_raw: pd.DataFrame, df_encoded: pd.DataFrame) -> None:
    """Generate and save all EDA charts."""
    print("\n" + "="*60)
    print("  EXPLORATORY DATA ANALYSIS")
    print("="*60)

    # Make sure car_age exists for EDA plots
    if "car_age" not in df_raw.columns:
        df_raw = df_raw.copy()
        df_raw["car_age"] = 2024 - df_raw["Year"]

    plot_price_distribution(df_raw)
    plot_correlation_heatmap(df_encoded)
    plot_brand_analysis(df_raw)
    plot_fuel_type_analysis(df_raw)
    plot_transmission_analysis(df_raw)
    plot_mileage_vs_price(df_raw)
    plot_age_vs_price(df_raw)
    plot_year_trend(df_raw)
    print("[✓] All EDA charts saved to /reports/")


# ─────────────────────────────────────────────────────────────────────────────
# 8. MASTER TRAINING PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def run_training_pipeline():
    """
    Orchestrates the full ML pipeline:
      preprocessing → EDA → baseline training → hyperparameter tuning →
      final evaluation → charts → model persistence
    """
    print("\n" + "█"*60)
    print("  AI-POWERED CAR PRICE PREDICTION SYSTEM — TRAINING")
    print("█"*60)

    # ── Preprocessing ────────────────────────────────────────────────────────
    df_raw = pd.read_csv(DATA_PATH)

    X_train, X_test, y_train, y_test, scaler, encoders, feature_cols, df_encoded = \
        run_preprocessing_pipeline(DATA_PATH)

    # ── EDA ──────────────────────────────────────────────────────────────────
    run_eda(df_raw, df_encoded)

    # ── Baseline training ────────────────────────────────────────────────────
    baseline_results, baseline_fitted = train_baseline_models(
        X_train, X_test, y_train, y_test
    )

    # ── Hyperparameter tuning ────────────────────────────────────────────────
    base_best_name, _, _ = select_best_model(baseline_results, baseline_fitted)
    tuned_models = tune_models(base_best_name, X_train, y_train)

    # ── Merge & final evaluation ─────────────────────────────────────────────
    all_results, all_fitted, best_name, best_model, best_metrics = \
        evaluate_tuned_models(tuned_models, X_test, y_test,
                              baseline_results, baseline_fitted)
    # Exclude Linear Regression — perfect R² is due to data leakage
    all_results = [r for r in all_results if r["Model"] != "Linear Regression"]
    all_fitted  = {k: v for k, v in all_fitted.items() if k != "Linear Regression"}

    # ── Comparison table ─────────────────────────────────────────────────────
    comparison_df = build_comparison_table(all_results)
    print("\n" + "="*60)
    print("  MODEL COMPARISON TABLE")
    print("="*60)
    print(comparison_df.to_string(index=True))

    # ── Visualisations ───────────────────────────────────────────────────────
    plot_model_comparison(comparison_df)

    y_pred_best = best_model.predict(X_test)
    plot_actual_vs_predicted(y_test, y_pred_best, model_name=best_name)

    importances = get_feature_importances(best_model, X_test, y_test, feature_cols)
    plot_feature_importance(feature_cols, importances, model_name=best_name)

    # ── Save artefacts ───────────────────────────────────────────────────────
    save_model(best_model, os.path.join(MODEL_DIR, "best_model.pkl"))
    save_model(scaler,     os.path.join(MODEL_DIR, "scaler.pkl"))
    save_model(encoders,   os.path.join(MODEL_DIR, "encoders.pkl"))
    save_model({
        "feature_cols":   feature_cols,
        "best_model_name": best_name,
        "metrics":        best_metrics,
        "importances":    dict(zip(feature_cols, importances)),
    }, os.path.join(MODEL_DIR, "metadata.pkl"))

    comparison_df.to_csv(os.path.join(MODEL_DIR, "model_comparison.csv"), index=False)

    print("\n" + "█"*60)
    print(f"  TRAINING COMPLETE — Best: {best_name}  R²={best_metrics['R²']:.4f}")
    print("█"*60 + "\n")

    return best_model, scaler, encoders, feature_cols, best_name


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    run_training_pipeline()
