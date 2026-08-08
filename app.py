"""
FactoryIQ – Streamlit Web UI
Run with:  streamlit run app.py
"""

import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import shap
import streamlit as st
from PIL import Image
import os

warnings.filterwarnings("ignore")

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FactoryIQ",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

MACHINES  = ["M1", "M2", "M3", "M4", "M5"]
MATERIALS = ["Aluminium", "Copper", "Steel", "Titanium"]

MACHINE_CONTEXT = {
    "M1": ("🟢", "28% defect rate — healthy"),
    "M2": ("🟢", "30% defect rate — healthy"),
    "M3": ("🟠", "52% defect rate — inspect"),
    "M4": ("🟡", "39% defect rate — monitor"),
    "M5": ("🔴", "60% defect rate — flag for maintenance"),
}

NICE_NAMES = [
    "Temperature (°C)", "Pressure (bar)", "Speed (RPM)",
    "Feed Rate (mm/rev)", "Tool Wear (%)", "Material Hardness",
    "Production Time (min)", "Machine ID", "Material Type",
]

# ── Load models (cached) ──────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    with open("outputs/models/random_forest.pkl", "rb") as f:
        rf = pickle.load(f)
    with open("outputs/models/xgboost.pkl", "rb") as f:
        xgb = pickle.load(f)
    with open("outputs/models/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    return rf, xgb, scaler

@st.cache_data
def load_dataset():
    return pd.read_csv("data/manufacturing_data.csv")

# ── Prediction helper ─────────────────────────────────────────────────────────
def run_prediction(params, rf, xgb):
    machine_enc  = MACHINES.index(params["machine_id"])
    material_enc = MATERIALS.index(params["material"])

    row = np.array([[
        params["temperature"], params["pressure"], params["speed"],
        params["feed_rate"],   params["tool_wear"], params["material_hardness"],
        params["production_time"], machine_enc, material_enc,
    ]])
    row_df = pd.DataFrame(row, columns=[
        "temperature","pressure","speed","feed_rate","tool_wear",
        "material_hardness","production_time","machine_enc","material_enc",
    ])

    rf_prob  = rf.predict_proba(row)[0][1]
    xgb_prob = xgb.predict_proba(row)[0][1]
    avg_prob = (rf_prob + xgb_prob) / 2

    explainer = shap.TreeExplainer(xgb)
    shap_vals = explainer(row_df)
    shap_series = pd.Series(shap_vals.values[0], index=NICE_NAMES)

    return avg_prob, rf_prob, xgb_prob, shap_series, shap_vals, row_df

def shap_waterfall_fig(shap_vals, row_df):
    exp = shap.Explanation(
        values        = shap_vals.values[0],
        base_values   = shap_vals.base_values[0],
        data          = row_df.iloc[0].values,
        feature_names = NICE_NAMES,
    )
    fig, ax = plt.subplots(figsize=(8, 4))
    shap.waterfall_plot(exp, max_display=9, show=False)
    plt.tight_layout()
    return fig

# ─────────────────────────────────────────────────────────────────────────────
#  SIDEBAR – navigation
# ─────────────────────────────────────────────────────────────────────────────
st.sidebar.image("https://img.icons8.com/fluency/96/factory.png", width=60)
st.sidebar.title("FactoryIQ")
st.sidebar.caption("Manufacturing Quality Predictor")

page = st.sidebar.radio(
    "Navigate",
    ["🔮 Predict Quality", "📊 Data Explorer", "🤖 Model Results", "🔍 SHAP Explainability"],
)

rf, xgb, scaler = load_models()
df = load_dataset()

# ─────────────────────────────────────────────────────────────────────────────
#  PAGE 1 – PREDICT
# ─────────────────────────────────────────────────────────────────────────────
if page == "🔮 Predict Quality":
    st.title("🔮 Predict Component Quality")
    st.markdown("Enter the process parameters below and click **Predict** to see if the component will pass inspection.")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Machine & Material")
        machine_id = st.selectbox("Machine ID", MACHINES)
        icon, ctx  = MACHINE_CONTEXT[machine_id]
        st.caption(f"{icon} {ctx}")
        material   = st.selectbox("Material", MATERIALS)

    with col2:
        st.subheader("Process Parameters")
        temperature = st.slider("Temperature (°C)",    200, 600, 380)
        pressure    = st.slider("Pressure (bar)",       20, 120,  60)
        speed       = st.slider("Speed (RPM)",         500, 3000, 1500)

    with col3:
        st.subheader("Tool & Timing")
        feed_rate        = st.slider("Feed Rate (mm/rev)", 0.05, 0.60, 0.25, step=0.01)
        tool_wear        = st.slider("Tool Wear (%)",       0,   100,   25)
        material_hardness = st.slider("Material Hardness (HV)", 30, 450, 200)
        production_time  = st.slider("Production Time (min)",   5, 180,  45)

    st.divider()

    if st.button("⚡ Predict", type="primary", use_container_width=True):
        params = dict(
            machine_id=machine_id, material=material,
            temperature=temperature, pressure=pressure, speed=speed,
            feed_rate=feed_rate, tool_wear=tool_wear,
            material_hardness=material_hardness, production_time=production_time,
        )

        with st.spinner("Running models..."):
            avg_prob, rf_prob, xgb_prob, shap_series, shap_vals, row_df = run_prediction(params, rf, xgb)

        # ── Verdict banner ────────────────────────────────────────────────────
        if avg_prob >= 0.5:
            st.success(f"## ✅ PASS  —  {avg_prob:.1%} confidence this component passes")
        else:
            st.error(f"## ❌ FAIL  —  {1-avg_prob:.1%} confidence this component fails")

        # ── Metrics row ───────────────────────────────────────────────────────
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Pass Probability",   f"{avg_prob:.1%}")
        m2.metric("Random Forest",      f"{rf_prob:.1%}")
        m3.metric("XGBoost",            f"{xgb_prob:.1%}")
        m4.metric("Tool Wear Risk",     "HIGH ⚠️" if tool_wear > 50 else "OK ✅")

        st.divider()

        # ── SHAP explanation ──────────────────────────────────────────────────
        res_col1, res_col2 = st.columns([1, 1])

        with res_col1:
            st.subheader("What drove this prediction?")
            shap_sorted = shap_series.sort_values(key=abs, ascending=False).head(9)
            colors = ["#2ecc71" if v > 0 else "#e74c3c" for v in shap_sorted.values]
            fig, ax = plt.subplots(figsize=(6, 4))
            bars = ax.barh(shap_sorted.index[::-1], shap_sorted.values[::-1], color=colors[::-1])
            ax.axvline(0, color="black", linewidth=0.8)
            ax.set_xlabel("SHAP Value  (positive = pushes toward PASS)")
            ax.set_title("Feature Impact on This Prediction", fontweight="bold")
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close()

        with res_col2:
            st.subheader("SHAP Waterfall")
            wf_fig = shap_waterfall_fig(shap_vals, row_df)
            st.pyplot(wf_fig, use_container_width=True)
            plt.close()

        # ── Recommendations ───────────────────────────────────────────────────
        st.subheader("💡 Recommendations")
        recs = []
        if tool_wear > 50:
            recs.append(f"🔧 **Tool wear is {tool_wear}%** — schedule replacement before next run")
        if temperature < 300 or temperature > 450:
            recs.append(f"🌡️ **Temperature {temperature}°C** is outside optimal range (300–450°C)")
        if pressure < 40 or pressure > 80:
            recs.append(f"💨 **Pressure {pressure} bar** is outside optimal range (40–80 bar)")
        if machine_id in ["M3", "M5"]:
            recs.append(f"⚙️ **{machine_id}** has a high baseline defect rate — consider maintenance check")
        if feed_rate > 0.40:
            recs.append(f"⚡ **Feed rate {feed_rate} mm/rev** is aggressive — reduce to below 0.40")
        if not recs:
            recs.append("✅ All parameters are within acceptable ranges.")
        for r in recs:
            st.markdown(f"- {r}")

# ─────────────────────────────────────────────────────────────────────────────
#  PAGE 2 – DATA EXPLORER
# ─────────────────────────────────────────────────────────────────────────────
elif page == "📊 Data Explorer":
    st.title("📊 Data Explorer")

    # KPI row
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Components", f"{len(df):,}")
    k2.metric("Pass Rate",  f"{df['quality_pass'].mean():.1%}")
    k3.metric("Fail Rate",  f"{(1-df['quality_pass'].mean()):.1%}")
    k4.metric("Machines",   df["machine_id"].nunique())
    k5.metric("Materials",  df["material"].nunique())

    st.divider()

    tab1, tab2, tab3, tab4 = st.tabs(["Defect by Machine", "Defect by Material", "Feature Distributions", "Raw Data"])

    with tab1:
        img = Image.open("outputs/eda/03_defect_by_machine.png")
        st.image(img, use_container_width=True)

    with tab2:
        img = Image.open("outputs/eda/04_defect_by_material.png")
        st.image(img, use_container_width=True)

    with tab3:
        feature = st.selectbox("Choose feature", [
            "temperature","pressure","speed","feed_rate",
            "tool_wear","material_hardness","production_time"
        ])
        fig, ax = plt.subplots(figsize=(8, 4))
        for label, color in [("Pass", "#2ecc71"), ("Fail", "#e74c3c")]:
            subset = df[df["quality_pass"] == (1 if label == "Pass" else 0)][feature]
            ax.hist(subset, bins=40, alpha=0.55, color=color, label=label, density=True)
        ax.set_xlabel(feature.replace("_", " ").title())
        ax.set_ylabel("Density")
        ax.set_title(f"{feature.replace('_',' ').title()} Distribution by Quality Outcome",
                     fontweight="bold")
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

        st.caption("Tool Wear vs Defect Rate")
        img = Image.open("outputs/eda/05_tool_wear_vs_defect.png")
        st.image(img, use_container_width=True)

    with tab4:
        st.dataframe(df.head(200), use_container_width=True)
        st.caption("Showing first 200 rows")

# ─────────────────────────────────────────────────────────────────────────────
#  PAGE 3 – MODEL RESULTS
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🤖 Model Results":
    st.title("🤖 Model Results")

    metrics = pd.read_csv("outputs/evaluation/metrics_summary.csv")
    st.subheader("Performance Summary")
    st.dataframe(
        metrics.style.highlight_max(
            subset=["Accuracy","Precision","Recall","F1","ROC-AUC","Avg-PR"],
            color="#d4edda"
        ),
        use_container_width=True,
    )

    st.divider()

    tab1, tab2, tab3, tab4 = st.tabs(["Model Comparison", "ROC Curves", "PR Curves", "Confusion Matrices"])

    with tab1:
        st.image(Image.open("outputs/evaluation/model_comparison.png"), use_container_width=True)
    with tab2:
        st.image(Image.open("outputs/evaluation/roc_curves.png"), use_container_width=True)
    with tab3:
        st.image(Image.open("outputs/evaluation/pr_curves.png"), use_container_width=True)
    with tab4:
        st.image(Image.open("outputs/evaluation/confusion_matrices.png"), use_container_width=True)

    st.divider()
    st.subheader("Decision Tree Rules (top 4 levels)")
    with open("outputs/evaluation/decision_tree_rules.txt") as f:
        st.code(f.read(), language="text")

# ─────────────────────────────────────────────────────────────────────────────
#  PAGE 4 – SHAP EXPLAINABILITY
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🔍 SHAP Explainability":
    st.title("🔍 SHAP Explainability")
    st.markdown("SHAP (SHapley Additive exPlanations) shows **why** the model makes each prediction — not just what it predicts.")

    ranking = pd.read_csv("outputs/explainability/feature_ranking.csv")
    st.subheader("Feature Ranking (by SHAP importance)")
    st.dataframe(
        ranking.style.background_gradient(subset=["SHAP (XGBoost)"], cmap="YlOrRd"),
        use_container_width=True,
    )

    st.divider()

    tab1, tab2, tab3, tab4 = st.tabs(["Summary (Beeswarm)", "Feature Importance", "Dependence Plots", "Waterfall Examples"])

    with tab1:
        st.image(Image.open("outputs/explainability/shap_summary_beeswarm.png"), use_container_width=True)
        st.caption("Each dot is one component. Color = feature value (red=high, blue=low). X-axis = impact on prediction.")
    with tab2:
        st.image(Image.open("outputs/explainability/shap_feature_importance_bar.png"), use_container_width=True)
        st.image(Image.open("outputs/explainability/native_feature_importance.png"), use_container_width=True)
    with tab3:
        st.image(Image.open("outputs/explainability/shap_dependence_top3.png"), use_container_width=True)
        st.caption("Shows how each top feature's value affects the model's output.")
    with tab4:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Example: PASS prediction**")
            st.image(Image.open("outputs/explainability/shap_waterfall_pass.png"), use_container_width=True)
        with c2:
            st.markdown("**Example: FAIL prediction**")
            st.image(Image.open("outputs/explainability/shap_waterfall_fail.png"), use_container_width=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.sidebar.divider()
st.sidebar.caption("FactoryIQ v1.0 · Built with Streamlit")
