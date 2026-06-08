"""
=============================================================================
AI-Powered Car Price Prediction System
Module: utils.py
Description: Shared utility functions — metrics, charts, model I/O
=============================================================================
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend for file export
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ── Consistent plot style ────────────────────────────────────────────────────
sns.set_theme(style="darkgrid", palette="muted")
PLOT_DIR = os.path.join(os.path.dirname(__file__), "..", "reports")
os.makedirs(PLOT_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────────────────────────────────────

def compute_metrics(y_true, y_pred, model_name: str = "") -> dict:
    """Compute MAE, MSE, RMSE, and R² for a regression model."""
    mae  = mean_absolute_error(y_true, y_pred)
    mse  = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2   = r2_score(y_true, y_pred)

    metrics = {
        "Model": model_name,
        "MAE":   round(mae,  4),
        "MSE":   round(mse,  4),
        "RMSE":  round(rmse, 4),
        "R²":    round(r2,   4),
    }
    return metrics


def print_metrics(metrics: dict) -> None:
    """Pretty-print a metrics dictionary."""
    print(f"\n  {'─'*40}")
    print(f"  Model  : {metrics['Model']}")
    print(f"  MAE    : {metrics['MAE']:.4f}")
    print(f"  MSE    : {metrics['MSE']:.4f}")
    print(f"  RMSE   : {metrics['RMSE']:.4f}")
    print(f"  R²     : {metrics['R²']:.4f}")
    print(f"  {'─'*40}")


def build_comparison_table(results: list) -> pd.DataFrame:
    """Convert a list of metric dicts into a formatted DataFrame table."""
    df = pd.DataFrame(results)
    df = df.sort_values("R²", ascending=False).reset_index(drop=True)
    df.index += 1                       # 1-based rank
    return df


# ─────────────────────────────────────────────────────────────────────────────
# EDA PLOTS
# ─────────────────────────────────────────────────────────────────────────────

def plot_price_distribution(df: pd.DataFrame, price_col: str = "Selling_Price") -> str:
    """Histogram + KDE for the target variable."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Car Selling Price Distribution", fontsize=16, fontweight="bold")

    axes[0].hist(df[price_col], bins=40, color="#4C72B0", edgecolor="white", linewidth=0.6)
    axes[0].set_xlabel("Selling Price (Lakhs ₹)")
    axes[0].set_ylabel("Frequency")
    axes[0].set_title("Histogram")

    sns.kdeplot(df[price_col], ax=axes[1], fill=True, color="#DD8452")
    axes[1].set_xlabel("Selling Price (Lakhs ₹)")
    axes[1].set_title("Density Curve (KDE)")

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "price_distribution.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[✓] Saved: {path}")
    return path


def plot_correlation_heatmap(df: pd.DataFrame) -> str:
    """Heatmap of Pearson correlations for all numeric columns."""
    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr()

    mask = np.triu(np.ones_like(corr, dtype=bool))   # upper-triangle mask

    fig, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f",
        cmap="coolwarm", linewidths=0.5, ax=ax,
        annot_kws={"size": 9}
    )
    ax.set_title("Feature Correlation Heatmap", fontsize=15, fontweight="bold", pad=15)
    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "correlation_heatmap.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[✓] Saved: {path}")
    return path


def plot_brand_analysis(df_raw: pd.DataFrame) -> str:
    """Top-15 car names by median selling price (from raw, un-encoded df)."""
    brand_price = (
        df_raw.groupby("Car_Name")["Selling_Price"]
        .median()
        .sort_values(ascending=False)
        .head(15)
    )

    fig, ax = plt.subplots(figsize=(14, 6))
    brand_price.plot(kind="bar", ax=ax, color=sns.color_palette("viridis", 15), edgecolor="white")
    ax.set_title("Top 15 Car Models — Median Selling Price", fontsize=14, fontweight="bold")
    ax.set_xlabel("Car Model")
    ax.set_ylabel("Median Price (Lakhs ₹)")
    ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "brand_analysis.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[✓] Saved: {path}")
    return path


def plot_fuel_type_analysis(df_raw: pd.DataFrame) -> str:
    """Box-plot of selling price by fuel type."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Fuel Type Analysis", fontsize=14, fontweight="bold")

    # Count plot
    fuel_counts = df_raw["Fuel_Type"].value_counts()
    axes[0].bar(fuel_counts.index, fuel_counts.values,
                color=["#4C72B0", "#DD8452", "#55A868"], edgecolor="white")
    axes[0].set_title("Count by Fuel Type")
    axes[0].set_xlabel("Fuel Type")
    axes[0].set_ylabel("Count")

    # Box plot
    df_raw.boxplot(column="Selling_Price", by="Fuel_Type", ax=axes[1],
                   boxprops=dict(color="#4C72B0"),
                   medianprops=dict(color="red", linewidth=2))
    axes[1].set_title("Price Distribution by Fuel Type")
    axes[1].set_xlabel("Fuel Type")
    axes[1].set_ylabel("Selling Price (Lakhs ₹)")
    plt.suptitle("")   # suppress auto-title from boxplot
    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "fuel_type_analysis.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[✓] Saved: {path}")
    return path


def plot_transmission_analysis(df_raw: pd.DataFrame) -> str:
    """Pie + violin chart for transmission type."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Transmission Type Analysis", fontsize=14, fontweight="bold")

    trans_counts = df_raw["Transmission"].value_counts()
    axes[0].pie(trans_counts, labels=trans_counts.index, autopct="%1.1f%%",
                colors=["#4C72B0", "#DD8452"], startangle=140,
                wedgeprops={"edgecolor": "white", "linewidth": 2})
    axes[0].set_title("Share by Transmission")

    sns.violinplot(x="Transmission", y="Selling_Price", data=df_raw,
                   palette=["#4C72B0", "#DD8452"], ax=axes[1], inner="quartile")
    axes[1].set_title("Price Distribution by Transmission")
    axes[1].set_xlabel("Transmission")
    axes[1].set_ylabel("Selling Price (Lakhs ₹)")
    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "transmission_analysis.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[✓] Saved: {path}")
    return path


def plot_mileage_vs_price(df_raw: pd.DataFrame) -> str:
    """Scatter of Driven_kms vs Selling_Price coloured by Fuel_Type."""
    fig, ax = plt.subplots(figsize=(12, 6))
    palette = {"Petrol": "#4C72B0", "Diesel": "#DD8452", "CNG": "#55A868"}
    for fuel, grp in df_raw.groupby("Fuel_Type"):
        ax.scatter(grp["Driven_kms"], grp["Selling_Price"],
                   label=fuel, alpha=0.65, s=60,
                   color=palette.get(fuel, "grey"), edgecolors="white", linewidths=0.4)
    ax.set_xlabel("Driven (km)")
    ax.set_ylabel("Selling Price (Lakhs ₹)")
    ax.set_title("Mileage vs Selling Price", fontsize=14, fontweight="bold")
    ax.legend(title="Fuel Type")
    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "mileage_vs_price.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[✓] Saved: {path}")
    return path


def plot_age_vs_price(df_raw: pd.DataFrame) -> str:
    """Scatter of car_age vs Selling_Price with regression line."""
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.regplot(x="car_age", y="Selling_Price", data=df_raw, ax=ax,
                scatter_kws={"alpha": 0.5, "color": "#4C72B0", "s": 55},
                line_kws={"color": "red", "linewidth": 2})
    ax.set_xlabel("Car Age (Years)")
    ax.set_ylabel("Selling Price (Lakhs ₹)")
    ax.set_title("Car Age vs Selling Price", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "age_vs_price.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[✓] Saved: {path}")
    return path


def plot_year_trend(df_raw: pd.DataFrame) -> str:
    """Line chart: average selling price per year."""
    year_avg = df_raw.groupby("Year")["Selling_Price"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(year_avg["Year"], year_avg["Selling_Price"],
            marker="o", linewidth=2.5, color="#4C72B0", markersize=8)
    ax.fill_between(year_avg["Year"], year_avg["Selling_Price"], alpha=0.15, color="#4C72B0")
    ax.set_xlabel("Year")
    ax.set_ylabel("Average Selling Price (Lakhs ₹)")
    ax.set_title("Average Car Price by Manufacturing Year", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "year_trend.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[✓] Saved: {path}")
    return path


def plot_model_comparison(comparison_df: pd.DataFrame) -> str:
    """Bar chart comparing model R² scores."""
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = sns.color_palette("viridis", len(comparison_df))
    bars = ax.barh(comparison_df["Model"], comparison_df["R²"],
                   color=colors, edgecolor="white", height=0.55)

    # Annotate bars
    for bar, val in zip(bars, comparison_df["R²"]):
        ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=11, fontweight="bold")

    ax.set_xlabel("R² Score (higher = better)")
    ax.set_title("Model Performance Comparison — R² Score", fontsize=14, fontweight="bold")
    ax.set_xlim(0, 1.08)
    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "model_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[✓] Saved: {path}")
    return path


def plot_feature_importance(feature_names: list, importances: np.ndarray,
                             model_name: str = "Best Model") -> str:
    """Horizontal bar chart for feature importances."""
    fi = pd.Series(importances, index=feature_names).sort_values()
    fig, ax = plt.subplots(figsize=(10, 7))
    colors = sns.color_palette("coolwarm_r", len(fi))
    fi.plot(kind="barh", ax=ax, color=colors, edgecolor="white")
    ax.set_title(f"Feature Importance — {model_name}", fontsize=14, fontweight="bold")
    ax.set_xlabel("Importance Score")
    for i, (val, name) in enumerate(zip(fi.values, fi.index)):
        ax.text(val + 0.001, i, f"{val:.4f}", va="center", fontsize=9)
    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "feature_importance.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[✓] Saved: {path}")
    return path


def plot_actual_vs_predicted(y_test, y_pred, model_name: str = "Best Model") -> str:
    """Scatter of actual vs predicted prices with perfect-fit diagonal."""
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.scatter(y_test, y_pred, alpha=0.55, s=60,
               color="#4C72B0", edgecolors="white", linewidths=0.4, label="Predictions")
    lims = [min(y_test.min(), min(y_pred)), max(y_test.max(), max(y_pred))]
    ax.plot(lims, lims, "r--", linewidth=2, label="Perfect Fit")
    ax.set_xlabel("Actual Price (Lakhs ₹)")
    ax.set_ylabel("Predicted Price (Lakhs ₹)")
    ax.set_title(f"Actual vs Predicted — {model_name}", fontsize=14, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "actual_vs_predicted.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[✓] Saved: {path}")
    return path


# ─────────────────────────────────────────────────────────────────────────────
# MODEL PERSISTENCE
# ─────────────────────────────────────────────────────────────────────────────

def save_model(obj, filepath: str) -> None:
    """Persist any object (model / scaler / encoder dict) via joblib."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(obj, filepath)
    print(f"[✓] Saved: {filepath}")


def load_model(filepath: str):
    """Load a joblib-serialised object."""
    obj = joblib.load(filepath)
    print(f"[✓] Loaded: {filepath}")
    return obj
