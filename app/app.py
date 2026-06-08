"""
=============================================================================
AI-Powered Car Price Prediction System
Module: app/app.py
Description: Full Streamlit web application for car price prediction
Run with: streamlit run app/app.py
=============================================================================
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import streamlit as st

# ── Add src to path so app can import project modules ─────────────────────────
BASE_DIR = r"C:\Users\CHAITANYA REDDY\Downloads\car price"
SRC_DIR  = os.path.join(BASE_DIR, "src")
sys.path.insert(0, SRC_DIR)

from predict import load_artifacts, predict_price

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="AutoPrice AI — Car Price Predictor",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CUSTOM CSS — MODERN DARK THEME
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
/* ── Base ───────────────────────────────────────────────────── */
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0f0f1a 0%, #141428 50%, #0f1a0f 100%);
    font-family: 'Inter', 'Segoe UI', sans-serif;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d0d1f 0%, #1a1a35 100%);
    border-right: 1px solid #2a2a4a;
}

/* ── Hero banner ─────────────────────────────────────────────── */
.hero-banner {
    background: linear-gradient(135deg, #6c63ff 0%, #3ecf8e 60%, #f7c59f 100%);
    border-radius: 20px;
    padding: 2.5rem 3rem;
    margin-bottom: 2rem;
    text-align: center;
    box-shadow: 0 12px 40px rgba(108,99,255,0.35);
}
.hero-banner h1 {
    font-size: 2.8rem;
    font-weight: 800;
    color: white;
    margin: 0 0 0.4rem 0;
    text-shadow: 0 2px 8px rgba(0,0,0,0.3);
}
.hero-banner p {
    font-size: 1.15rem;
    color: rgba(255,255,255,0.88);
    margin: 0;
}

/* ── Metric cards ────────────────────────────────────────────── */
.metric-card {
    background: linear-gradient(135deg, #1e1e3f 0%, #252545 100%);
    border: 1px solid #3a3a6a;
    border-radius: 16px;
    padding: 1.5rem;
    text-align: center;
    box-shadow: 0 4px 20px rgba(0,0,0,0.3);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.metric-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 8px 30px rgba(108,99,255,0.3);
}
.metric-card .label {
    font-size: 0.85rem;
    color: #9090c0;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-bottom: 0.5rem;
}
.metric-card .value {
    font-size: 2rem;
    font-weight: 700;
    color: #6c63ff;
}
.metric-card .unit {
    font-size: 1rem;
    color: #9090c0;
    margin-left: 4px;
}

/* ── Prediction result ───────────────────────────────────────── */
.prediction-box {
    background: linear-gradient(135deg, #1a3a2a 0%, #0f2a1a 100%);
    border: 2px solid #3ecf8e;
    border-radius: 20px;
    padding: 2.5rem;
    text-align: center;
    box-shadow: 0 8px 40px rgba(62,207,142,0.2);
}
.prediction-box .price {
    font-size: 3.5rem;
    font-weight: 800;
    color: #3ecf8e;
}
.prediction-box .range {
    font-size: 1rem;
    color: #9090c0;
    margin-top: 0.5rem;
}

/* ── Section headings ────────────────────────────────────────── */
.section-heading {
    font-size: 1.4rem;
    font-weight: 700;
    color: #ffffff;
    border-left: 4px solid #6c63ff;
    padding-left: 0.75rem;
    margin: 1.5rem 0 1rem 0;
}

/* ── Badges ──────────────────────────────────────────────────── */
.badge {
    display: inline-block;
    padding: 0.25rem 0.75rem;
    border-radius: 20px;
    font-size: 0.8rem;
    font-weight: 600;
}
.badge-green { background: rgba(62,207,142,0.15); color: #3ecf8e; border: 1px solid #3ecf8e; }
.badge-blue  { background: rgba(108,99,255,0.15); color: #6c63ff; border: 1px solid #6c63ff; }
.badge-amber { background: rgba(247,197,159,0.15); color: #f7c59f; border: 1px solid #f7c59f; }

/* ── Sidebar labels ──────────────────────────────────────────── */
[data-testid="stSidebar"] label {
    color: #c0c0e0 !important;
    font-weight: 500;
}

/* ── Divider ─────────────────────────────────────────────────── */
hr { border-color: #2a2a4a; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# LOAD MODEL ARTEFACTS (cached so they load once)
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading AI model …")
def get_artifacts():
    model_dir = os.path.join(BASE_DIR, "models")
    return load_artifacts(model_dir)


# ─────────────────────────────────────────────────────────────────────────────
# HELPER — MATPLOTLIB FIGURES
# ─────────────────────────────────────────────────────────────────────────────

def make_feature_importance_chart(importances: dict) -> plt.Figure:
    """Horizontal bar chart styled for dark background."""
    items = sorted(importances.items(), key=lambda x: x[1])
    labels = [i[0].replace("_", " ").title() for i in items]
    values = [i[1] for i in items]
    colors = plt.cm.plasma(np.linspace(0.25, 0.9, len(values)))  # type: ignore

    fig, ax = plt.subplots(figsize=(9, max(4, len(items) * 0.5)))
    fig.patch.set_facecolor("#1e1e3f")
    ax.set_facecolor("#1e1e3f")

    bars = ax.barh(labels, values, color=colors, edgecolor="none", height=0.6)
    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=9, color="#c0c0e0")

    ax.set_xlabel("Importance Score", color="#c0c0e0")
    ax.set_title("Feature Importance — What Drives Price?",
                 color="white", fontsize=13, fontweight="bold", pad=12)
    ax.tick_params(colors="#c0c0e0")
    ax.spines[:].set_color("#3a3a6a")
    ax.set_xlim(0, max(values) * 1.18)
    plt.tight_layout()
    return fig


def make_confidence_gauge(predicted: float, low: float, high: float) -> plt.Figure:
    """Horizontal confidence band visualization."""
    fig, ax = plt.subplots(figsize=(8, 2))
    fig.patch.set_facecolor("#0f2a1a")
    ax.set_facecolor("#0f2a1a")

    ax.barh(0, high - low, left=low, height=0.5,
            color="#3ecf8e", alpha=0.25, linewidth=0)
    ax.axvline(predicted, color="#3ecf8e", linewidth=3, label=f"₹{predicted:.2f}L")
    ax.set_xlim(max(0, low * 0.8), high * 1.2)
    ax.set_yticks([])
    ax.tick_params(colors="#9090c0", labelsize=9)
    ax.spines[:].set_color("#2a4a3a")
    ax.set_title("Price Confidence Range (±10 %)", color="#9090c0",
                 fontsize=10, pad=8)

    ax.text(low,   -0.45, f"₹{low:.2f}L",  ha="center", fontsize=9, color="#9090c0")
    ax.text(high,  -0.45, f"₹{high:.2f}L", ha="center", fontsize=9, color="#9090c0")
    ax.text(predicted, 0.5, f"₹{predicted:.2f}L",
            ha="center", fontsize=10, color="#3ecf8e", fontweight="bold")

    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR — INPUT FORM
# ─────────────────────────────────────────────────────────────────────────────

def render_sidebar():
    st.sidebar.markdown("""
    <div style='text-align:center; padding: 1rem 0 0.5rem 0;'>
        <span style='font-size:2.5rem;'>🚗</span>
        <h2 style='color:#6c63ff; margin:0; font-size:1.3rem;'>AutoPrice AI</h2>
        <p style='color:#9090c0; font-size:0.8rem; margin:0;'>Enter Car Details Below</p>
    </div>
    <hr style='border-color:#2a2a4a;'>
    """, unsafe_allow_html=True)

    car_names = [
        "swift", "dzire", "wagon r", "alto", "baleno", "ertiga", "vitara brezza",
        "s-cross", "ciaz", "ignis", "sx4", "ritz", "omni", "eeco",
        "innova", "fortuner", "corolla altis", "etios", "yaris", "camry",
        "honda city", "honda amaze", "honda jazz", "honda wrv", "honda cr-v",
        "city", "brio", "accord", "elite i20", "i20", "grand i10", "xcent",
        "creta", "verna", "elantra", "tucson", "santro", "hyundai eon",
        "scorpio", "xuv500", "thar", "bolero", "tuv 300", "marazzo",
        "duster", "kwid", "triber", "captur",
        "tiago", "tigor", "nexon", "harrier", "safari",
        "polo", "vento", "ameo", "tiguan",
        "swift dzire", "alto 800", "alto k10",
    ]

    st.sidebar.subheader("🚘 Car Identity")
    car_name     = st.sidebar.selectbox("Car Model", sorted(car_names), index=0)
    year         = st.sidebar.slider("Manufacturing Year", 2000, 2024, 2017)
    present_price = st.sidebar.number_input(
        "Current Market Price (Lakhs ₹)", min_value=0.5, max_value=200.0,
        value=6.87, step=0.1, format="%.2f",
        help="The car's current showroom / market price in Lakhs"
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("⚙️ Car Specifications")
    fuel_type    = st.sidebar.selectbox("Fuel Type", ["Petrol", "Diesel", "CNG"])
    transmission = st.sidebar.selectbox("Transmission", ["Manual", "Automatic"])
    selling_type = st.sidebar.selectbox("Seller Type", ["Dealer", "Individual"])
    owner        = st.sidebar.selectbox(
        "Owner Count",
        [0, 1, 3],
        format_func=lambda x: {0: "First Owner", 1: "Second Owner", 3: "Third+ Owner"}[x]
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("📏 Usage")
    driven_kms = st.sidebar.slider(
        "Kilometres Driven", 500, 500_000, 42_000, step=500,
        format="%d km"
    )

    st.sidebar.markdown("---")
    predict_btn = st.sidebar.button(
        "🔮  Predict Price", use_container_width=True,
        type="primary"
    )

    return {
        "Car_Name":      car_name,
        "Year":          year,
        "Present_Price": present_price,
        "Driven_kms":    driven_kms,
        "Fuel_Type":     fuel_type,
        "Selling_type":  selling_type,
        "Transmission":  transmission,
        "Owner":         owner,
    }, predict_btn


# ─────────────────────────────────────────────────────────────────────────────
# MAIN APP
# ─────────────────────────────────────────────────────────────────────────────

def main():
    # ── Hero banner ──────────────────────────────────────────────────────────
    st.markdown("""
    <div class="hero-banner">
        <h1>🚗 AutoPrice AI</h1>
        <p>AI-Powered Used Car Price Prediction System &nbsp;|&nbsp;
           Production-Grade Machine Learning &nbsp;|&nbsp;
           Powered by Anthropic-era Engineering</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Load artifacts ────────────────────────────────────────────────────────
    try:
        model, scaler, encoders, metadata = get_artifacts()
        model_name = metadata.get("best_model_name", "ML Model")
        model_r2   = metadata.get("metrics", {}).get("R²", 0)
        model_mae  = metadata.get("metrics", {}).get("MAE", 0)
        model_rmse = metadata.get("metrics", {}).get("RMSE", 0)
        artifacts_loaded = True
    except Exception as e:
        st.warning(f"⚠️ Models not found. Please run training first: `python src/train.py`\n\n{e}")
        artifacts_loaded = False
        model = scaler = encoders = metadata = None
        model_name = "Not Trained"
        model_r2 = model_mae = model_rmse = 0

    # ── Model status metrics ──────────────────────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="label">Best Model</div>
            <div class="value" style="font-size:1.2rem;">{model_name}</div>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="label">R² Score</div>
            <div class="value">{model_r2:.3f}</div>
        </div>""", unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="label">MAE</div>
            <div class="value">{model_mae:.2f}<span class="unit">L</span></div>
        </div>""", unsafe_allow_html=True)
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="label">RMSE</div>
            <div class="value">{model_rmse:.2f}<span class="unit">L</span></div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Sidebar ───────────────────────────────────────────────────────────────
    raw_input, predict_btn = render_sidebar()

    # ── Session state: store last prediction ──────────────────────────────────
    if "result" not in st.session_state:
        st.session_state.result = None

    if predict_btn and artifacts_loaded:
        with st.spinner("🤖 Calculating price …"):
            try:
                result = predict_price(
                    raw_input,
                    model=model, scaler=scaler,
                    encoders=encoders, metadata=metadata
                )
                st.session_state.result = result
                st.session_state.raw    = raw_input
            except Exception as e:
                st.error(f"Prediction failed: {e}")

    # ── Display results ───────────────────────────────────────────────────────
    if st.session_state.result:
        result = st.session_state.result
        raw    = st.session_state.raw

        # ── Main prediction box ───────────────────────────────────────────────
        left, right = st.columns([1, 1])

        with left:
            st.markdown('<p class="section-heading">💰 Predicted Selling Price</p>',
                        unsafe_allow_html=True)
            st.markdown(f"""
            <div class="prediction-box">
                <div class="price">₹ {result['predicted_price']:.2f} L</div>
                <div class="range">
                    Confidence Band: ₹ {result['confidence_low']} L – ₹ {result['confidence_high']} L
                </div>
                <br>
                <span class="badge badge-green">AI Prediction</span>&nbsp;
                <span class="badge badge-blue">{result['model_used']}</span>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            fig_gauge = make_confidence_gauge(
                result["predicted_price"],
                result["confidence_low"],
                result["confidence_high"],
            )
            st.pyplot(fig_gauge, use_container_width=True)
            plt.close()

        with right:
            st.markdown('<p class="section-heading">📋 Car Summary</p>',
                        unsafe_allow_html=True)

            age   = 2024 - raw["Year"]
            depr  = round(raw["Present_Price"] - result["predicted_price"], 2)
            depr_pct = round(depr / raw["Present_Price"] * 100, 1) if raw["Present_Price"] else 0

            summary_data = {
                "🚗 Model":          raw["Car_Name"].title(),
                "📅 Year":           raw["Year"],
                "⛽ Fuel":           raw["Fuel_Type"],
                "🔄 Transmission":   raw["Transmission"],
                "👤 Seller":         raw["Selling_type"],
                "🔑 Owner":          {0:"1st",1:"2nd",3:"3rd+"}[raw["Owner"]],
                "📍 Kms Driven":     f"{raw['Driven_kms']:,} km",
                "🏷️ Market Price":   f"₹ {raw['Present_Price']:.2f} L",
                "📉 Depreciation":   f"₹ {depr:.2f} L  ({depr_pct}%)",
                "🎂 Car Age":        f"{age} years",
            }
            for k, v in summary_data.items():
                col_a, col_b = st.columns([1.4, 1.6])
                col_a.markdown(f"<span style='color:#9090c0;font-size:0.9rem;'>{k}</span>",
                                unsafe_allow_html=True)
                col_b.markdown(f"<span style='color:#ffffff;font-size:0.9rem;font-weight:600;'>{v}</span>",
                                unsafe_allow_html=True)

        st.markdown("---")

        # ── Feature importance & explanation ─────────────────────────────────
        st.markdown('<p class="section-heading">🔍 Prediction Explanation — Feature Importance</p>',
                    unsafe_allow_html=True)

        if result.get("feature_importances"):
            fig_fi = make_feature_importance_chart(result["feature_importances"])
            st.pyplot(fig_fi, use_container_width=True)
            plt.close()

            # Top-3 natural language explanation
            top3 = sorted(result["feature_importances"].items(),
                          key=lambda x: -x[1])[:3]
            st.markdown("**Why this price?** The top factors driving this prediction:")
            for feat, imp in top3:
                nice = feat.replace("_", " ").title()
                pct  = round(imp * 100, 1)
                st.markdown(f"- **{nice}** contributed **{pct}%** to the prediction")

        else:
            st.info("Feature importances not available for this model.")

    else:
        # ── Welcome / instruction panel ───────────────────────────────────────
        st.markdown('<p class="section-heading">👈 Enter car details in the sidebar to get started</p>',
                    unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("""
            <div class="metric-card">
                <div style="font-size:2rem;">🤖</div>
                <div class="label" style="margin-top:0.5rem;">AI-Powered</div>
                <p style="color:#9090c0;font-size:0.85rem;">
                    Ensemble ML models trained on real market data for accurate valuations.
                </p>
            </div>""", unsafe_allow_html=True)
        with c2:
            st.markdown("""
            <div class="metric-card">
                <div style="font-size:2rem;">⚡</div>
                <div class="label" style="margin-top:0.5rem;">Instant Results</div>
                <p style="color:#9090c0;font-size:0.85rem;">
                    Get price predictions in milliseconds with confidence intervals.
                </p>
            </div>""", unsafe_allow_html=True)
        with c3:
            st.markdown("""
            <div class="metric-card">
                <div style="font-size:2rem;">📊</div>
                <div class="label" style="margin-top:0.5rem;">Explainable AI</div>
                <p style="color:#9090c0;font-size:0.85rem;">
                    Understand why the model predicted a particular price with feature importance charts.
                </p>
            </div>""", unsafe_allow_html=True)

    # ── Footer ────────────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown(
        "<p style='text-align:center; color:#4a4a7a; font-size:0.8rem;'>"
        "AutoPrice AI &nbsp;|&nbsp; AI-Powered Car Price Prediction System &nbsp;|&nbsp; "
        "Built with Scikit-Learn + Streamlit &nbsp;|&nbsp; "
        "Portfolio Project — Data Science Internship"
        "</p>",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
