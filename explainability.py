"""
SHAP Explainability & Feature Importance
Explains the best model (XGBoost) using SHAP values and also
plots native feature importance for tree-based models.
"""

import os
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap

from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")
os.makedirs("outputs/explainability", exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 120,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

FEATURE_NAMES = [
    "temperature", "pressure", "speed", "feed_rate",
    "tool_wear", "material_hardness", "production_time",
    "machine_enc", "material_enc",
]

FEATURE_LABELS = {
    "temperature":       "Temperature (°C)",
    "pressure":          "Pressure (bar)",
    "speed":             "Speed (RPM)",
    "feed_rate":         "Feed Rate (mm/rev)",
    "tool_wear":         "Tool Wear (%)",
    "material_hardness": "Material Hardness",
    "production_time":   "Production Time (min)",
    "machine_enc":       "Machine ID",
    "material_enc":      "Material Type",
}

NICE_NAMES = [FEATURE_LABELS[f] for f in FEATURE_NAMES]


def load_data_and_models():
    df = pd.read_csv("data/manufacturing_data.csv")

    le_machine  = LabelEncoder()
    le_material = LabelEncoder()
    df["machine_enc"]  = le_machine.fit_transform(df["machine_id"])
    df["material_enc"] = le_material.fit_transform(df["material"])

    X = df[FEATURE_NAMES].values
    y = df["quality_pass"].values

    from sklearn.model_selection import train_test_split
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2,
                                            random_state=42, stratify=y)
    X_test_df = pd.DataFrame(X_test, columns=FEATURE_NAMES)

    with open("outputs/models/xgboost.pkl",       "rb") as f: xgb  = pickle.load(f)
    with open("outputs/models/random_forest.pkl", "rb") as f: rf   = pickle.load(f)
    with open("outputs/models/decision_tree.pkl", "rb") as f: dt   = pickle.load(f)

    return X_test, X_test_df, y_test, xgb, rf, dt, df


# ── 1. Native feature importance (all tree models) ───────────────────────────
def plot_native_importance(rf, dt, xgb):
    models = {
        "Random Forest": (rf,  "#2ecc71"),
        "Decision Tree": (dt,  "#f39c12"),
        "XGBoost":       (xgb, "#e74c3c"),
    }
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for ax, (name, (model, color)) in zip(axes, models.items()):
        imps = model.feature_importances_
        idx  = np.argsort(imps)
        bars = ax.barh([NICE_NAMES[i] for i in idx], imps[idx],
                       color=color, alpha=0.85)
        ax.set_title(name, fontweight="bold", fontsize=11)
        ax.set_xlabel("Importance")
        for bar, v in zip(bars, imps[idx]):
            ax.text(v + 0.001, bar.get_y() + bar.get_height() / 2,
                    f"{v:.3f}", va="center", fontsize=8)

    plt.suptitle("Native Feature Importance – Tree Models",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("outputs/explainability/native_feature_importance.png")
    plt.close()
    print("  ✓ Native feature importance saved.")


# ── 2. SHAP values – XGBoost ─────────────────────────────────────────────────
def compute_shap(xgb, X_test_df):
    print("  Computing SHAP values (TreeExplainer)...", end=" ")
    explainer   = shap.TreeExplainer(xgb)
    shap_values = explainer(X_test_df)   # returns Explanation object
    print("done.")
    return explainer, shap_values


# ── 3. SHAP summary (beeswarm) ───────────────────────────────────────────────
def plot_shap_summary(shap_values, X_test_df):
    fig, ax = plt.subplots(figsize=(9, 6))
    shap.summary_plot(
        shap_values.values, X_test_df,
        feature_names=NICE_NAMES,
        show=False, plot_size=None,
    )
    plt.title("SHAP Summary (Beeswarm) – XGBoost",
              fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig("outputs/explainability/shap_summary_beeswarm.png",
                bbox_inches="tight")
    plt.close()
    print("  ✓ SHAP beeswarm plot saved.")


# ── 4. SHAP bar (mean |SHAP|) ────────────────────────────────────────────────
def plot_shap_bar(shap_values, X_test_df):
    mean_abs = np.abs(shap_values.values).mean(axis=0)
    idx = np.argsort(mean_abs)

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(mean_abs)))
    bars = ax.barh([NICE_NAMES[i] for i in idx], mean_abs[idx],
                   color=[colors[i] for i in idx])
    for bar, v in zip(bars, mean_abs[idx]):
        ax.text(v + 0.001, bar.get_y() + bar.get_height() / 2,
                f"{v:.4f}", va="center", fontsize=9)
    ax.set_xlabel("Mean |SHAP Value|")
    ax.set_title("Feature Importance via SHAP – XGBoost",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("outputs/explainability/shap_feature_importance_bar.png")
    plt.close()
    print("  ✓ SHAP feature importance bar saved.")


# ── 5. SHAP dependence plots for top-3 features ──────────────────────────────
def plot_shap_dependence(shap_values, X_test_df):
    mean_abs  = np.abs(shap_values.values).mean(axis=0)
    top3_idx  = np.argsort(mean_abs)[-3:][::-1]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, feat_idx in zip(axes, top3_idx):
        feat_name = FEATURE_NAMES[feat_idx]
        ax.scatter(
            X_test_df.iloc[:, feat_idx],
            shap_values.values[:, feat_idx],
            alpha=0.25, s=8, c=shap_values.values[:, feat_idx],
            cmap="RdYlGn", edgecolors="none",
        )
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_xlabel(FEATURE_LABELS[feat_name])
        ax.set_ylabel("SHAP Value")
        ax.set_title(f"SHAP Dependence: {FEATURE_LABELS[feat_name]}",
                     fontweight="bold", fontsize=10)

    plt.suptitle("SHAP Dependence Plots – Top-3 Features",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("outputs/explainability/shap_dependence_top3.png")
    plt.close()
    print("  ✓ SHAP dependence plots saved.")


# ── 6. SHAP waterfall for individual predictions ─────────────────────────────
def plot_shap_waterfall(shap_values, X_test_df, y_test):
    # Pick one correctly predicted FAIL and one correctly predicted PASS
    from xgboost import XGBClassifier
    import pickle
    with open("outputs/models/xgboost.pkl", "rb") as f:
        xgb = pickle.load(f)
    preds = xgb.predict(X_test_df.values)

    fail_idx = np.where((preds == 0) & (y_test == 0))[0]
    pass_idx = np.where((preds == 1) & (y_test == 1))[0]

    for label, indices in [("FAIL", fail_idx), ("PASS", pass_idx)]:
        if len(indices) == 0:
            continue
        i = indices[0]
        # Build a single-sample Explanation
        exp = shap.Explanation(
            values         = shap_values.values[i],
            base_values    = shap_values.base_values[i],
            data           = X_test_df.iloc[i].values,
            feature_names  = NICE_NAMES,
        )
        fig, ax = plt.subplots(figsize=(9, 5))
        shap.waterfall_plot(exp, max_display=9, show=False)
        plt.title(f"SHAP Waterfall – Predicted {label} (Sample #{i})",
                  fontsize=12, fontweight="bold", pad=10)
        plt.tight_layout()
        plt.savefig(f"outputs/explainability/shap_waterfall_{label.lower()}.png",
                    bbox_inches="tight")
        plt.close()
    print("  ✓ SHAP waterfall plots saved.")


# ── 7. SHAP interaction heatmap (mean abs) ───────────────────────────────────
def plot_shap_heatmap(shap_values):
    mean_abs = np.abs(shap_values.values).mean(axis=0)
    # Outer product approximation as interaction proxy
    outer = np.outer(mean_abs, mean_abs)
    outer_df = pd.DataFrame(outer, index=NICE_NAMES, columns=NICE_NAMES)

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(outer_df, annot=True, fmt=".4f", cmap="YlOrRd",
                linewidths=0.4, ax=ax, cbar_kws={"shrink": 0.8},
                annot_kws={"size": 7})
    ax.set_title("Feature Interaction Proxy (SHAP mean |φ| × mean |φ|)",
                 fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig("outputs/explainability/shap_interaction_heatmap.png")
    plt.close()
    print("  ✓ SHAP interaction heatmap saved.")


# ── 8. Ranking summary table ─────────────────────────────────────────────────
def save_feature_ranking(shap_values, rf, xgb, dt):
    mean_shap = np.abs(shap_values.values).mean(axis=0)
    df_rank = pd.DataFrame({
        "Feature":          NICE_NAMES,
        "SHAP (XGBoost)":   mean_shap.round(5),
        "RF Importance":    rf.feature_importances_.round(5),
        "XGB Importance":   xgb.feature_importances_.round(5),
        "DT Importance":    dt.feature_importances_.round(5),
    })
    df_rank["SHAP Rank"] = df_rank["SHAP (XGBoost)"].rank(ascending=False).astype(int)
    df_rank = df_rank.sort_values("SHAP Rank")
    df_rank.to_csv("outputs/explainability/feature_ranking.csv", index=False)
    print("\n=== FEATURE RANKING (by SHAP) ===")
    print(df_rank.to_string(index=False))
    return df_rank


def run_explainability():
    print("\n=== SHAP EXPLAINABILITY ===")
    X_test, X_test_df, y_test, xgb, rf, dt, df = load_data_and_models()

    plot_native_importance(rf, dt, xgb)
    explainer, shap_values = compute_shap(xgb, X_test_df)
    plot_shap_summary(shap_values, X_test_df)
    plot_shap_bar(shap_values, X_test_df)
    plot_shap_dependence(shap_values, X_test_df)
    plot_shap_waterfall(shap_values, X_test_df, y_test)
    plot_shap_heatmap(shap_values)
    save_feature_ranking(shap_values, rf, xgb, dt)

    print("\n✓ Explainability analysis complete – saved to outputs/explainability/")


if __name__ == "__main__":
    run_explainability()
