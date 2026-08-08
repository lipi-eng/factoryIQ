"""
Model Training & Evaluation
Trains Logistic Regression, Decision Tree, Random Forest, XGBoost.
Produces comparison metrics and saves each model.
"""

import os
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, precision_score, recall_score,
    confusion_matrix, classification_report, roc_curve, precision_recall_curve,
    average_precision_score,
)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
os.makedirs("outputs/models", exist_ok=True)
os.makedirs("outputs/evaluation", exist_ok=True)

SEED = 42
PALETTE = {"Logistic Regression": "#3498db", "Decision Tree": "#f39c12",
           "Random Forest": "#2ecc71", "XGBoost": "#e74c3c"}


# ── Data preparation ──────────────────────────────────────────────────────────
def prepare_data(path: str = "data/manufacturing_data.csv"):
    df = pd.read_csv(path)

    # Encode categoricals
    le_machine  = LabelEncoder()
    le_material = LabelEncoder()
    df["machine_enc"]  = le_machine.fit_transform(df["machine_id"])
    df["material_enc"] = le_material.fit_transform(df["material"])

    FEATURES = [
        "temperature", "pressure", "speed", "feed_rate",
        "tool_wear", "material_hardness", "production_time",
        "machine_enc", "material_enc",
    ]
    TARGET = "quality_pass"

    X = df[FEATURES].values
    y = df[TARGET].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )

    # Scale for Logistic Regression
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    return (X_train, X_test, y_train, y_test,
            X_train_sc, X_test_sc,
            FEATURES, le_machine, le_material, scaler, df)


# ── Model definitions ─────────────────────────────────────────────────────────
def build_models():
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=SEED, class_weight="balanced"
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=8, min_samples_leaf=20, random_state=SEED, class_weight="balanced"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=12, min_samples_leaf=10,
            random_state=SEED, class_weight="balanced", n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=1, eval_metric="logloss",
            random_state=SEED, verbosity=0,
        ),
    }


# ── Evaluation helper ─────────────────────────────────────────────────────────
def evaluate(name, model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    return {
        "Model":     name,
        "Accuracy":  accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall":    recall_score(y_test, y_pred, zero_division=0),
        "F1":        f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC":   roc_auc_score(y_test, y_prob),
        "Avg-PR":    average_precision_score(y_test, y_prob),
        "y_pred":    y_pred,
        "y_prob":    y_prob,
    }


# ── Training loop ─────────────────────────────────────────────────────────────
def train_all_models(X_train, X_test, y_train, y_test,
                     X_train_sc, X_test_sc):
    models = build_models()
    results = {}

    print("\n=== MODEL TRAINING ===")
    for name, model in models.items():
        print(f"\n  Training {name}...", end=" ")
        if name == "Logistic Regression":
            model.fit(X_train_sc, y_train)
            res = evaluate(name, model, X_test_sc, y_test)
        else:
            model.fit(X_train, y_train)
            res = evaluate(name, model, X_test, y_test)

        res["model"] = model
        results[name] = res
        print(f"AUC={res['ROC-AUC']:.4f}  F1={res['F1']:.4f}  "
              f"Acc={res['Accuracy']:.4f}")

    return results


# ── Metric comparison table ───────────────────────────────────────────────────
def print_metrics_table(results: dict):
    rows = []
    for name, r in results.items():
        rows.append({
            "Model":     name,
            "Accuracy":  f"{r['Accuracy']:.4f}",
            "Precision": f"{r['Precision']:.4f}",
            "Recall":    f"{r['Recall']:.4f}",
            "F1":        f"{r['F1']:.4f}",
            "ROC-AUC":   f"{r['ROC-AUC']:.4f}",
            "Avg-PR":    f"{r['Avg-PR']:.4f}",
        })
    df = pd.DataFrame(rows).set_index("Model")
    print("\n=== METRICS SUMMARY ===")
    print(df.to_string())
    df.to_csv("outputs/evaluation/metrics_summary.csv")
    return df


# ── Confusion matrices ────────────────────────────────────────────────────────
def plot_confusion_matrices(results, y_test):
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    for ax, (name, r) in zip(axes, results.items()):
        cm = confusion_matrix(y_test, r["y_pred"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["Fail", "Pass"], yticklabels=["Fail", "Pass"],
                    cbar=False, linewidths=0.5)
        ax.set_title(name, fontweight="bold", fontsize=10)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    plt.suptitle("Confusion Matrices", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("outputs/evaluation/confusion_matrices.png")
    plt.close()
    print("  ✓ Confusion matrices saved.")


# ── ROC curves ───────────────────────────────────────────────────────────────
def plot_roc_curves(results, y_test):
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random")
    for name, r in results.items():
        fpr, tpr, _ = roc_curve(y_test, r["y_prob"])
        ax.plot(fpr, tpr, linewidth=2,
                color=PALETTE[name],
                label=f"{name}  (AUC={r['ROC-AUC']:.3f})")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves – All Models", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    plt.savefig("outputs/evaluation/roc_curves.png")
    plt.close()
    print("  ✓ ROC curves saved.")


# ── Precision-Recall curves ───────────────────────────────────────────────────
def plot_pr_curves(results, y_test):
    fig, ax = plt.subplots(figsize=(7, 6))
    baseline = y_test.mean()
    ax.axhline(baseline, color="k", linestyle="--", linewidth=1, label="Baseline")
    for name, r in results.items():
        prec, rec, _ = precision_recall_curve(y_test, r["y_prob"])
        ax.plot(rec, prec, linewidth=2,
                color=PALETTE[name],
                label=f"{name}  (AP={r['Avg-PR']:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves – All Models", fontsize=13, fontweight="bold")
    ax.legend(loc="upper right", fontsize=9)
    plt.tight_layout()
    plt.savefig("outputs/evaluation/pr_curves.png")
    plt.close()
    print("  ✓ Precision-Recall curves saved.")


# ── Bar chart: metric comparison ─────────────────────────────────────────────
def plot_metric_comparison(results):
    metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    model_names = list(results.keys())
    x = np.arange(len(metrics))
    width = 0.18

    fig, ax = plt.subplots(figsize=(12, 5))
    for i, name in enumerate(model_names):
        vals = [results[name][m] for m in metrics]
        bars = ax.bar(x + i * width, vals, width,
                      label=name, color=PALETTE[name], alpha=0.85)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.005,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, rotation=45)

    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(metrics, fontsize=11)
    ax.set_ylim(0.5, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison – Key Metrics", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("outputs/evaluation/model_comparison.png")
    plt.close()
    print("  ✓ Model comparison bar chart saved.")


# ── Decision tree text rules ──────────────────────────────────────────────────
def print_tree_rules(results, feature_names):
    dt = results["Decision Tree"]["model"]
    rules = export_text(dt, feature_names=feature_names, max_depth=4)
    with open("outputs/evaluation/decision_tree_rules.txt", "w") as f:
        f.write("Decision Tree Rules (top 4 levels)\n")
        f.write("=" * 60 + "\n")
        f.write(rules)
    print("  ✓ Decision tree rules saved.")


# ── Cross-validation ──────────────────────────────────────────────────────────
def cross_validate_best(results, X_train, y_train, X_train_sc, feature_names):
    print("\n=== 5-FOLD CROSS-VALIDATION (best model = XGBoost) ===")
    best_model = results["XGBoost"]["model"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = cross_val_score(best_model, X_train, y_train,
                             cv=cv, scoring="roc_auc", n_jobs=-1)
    print(f"  XGBoost ROC-AUC: {scores.mean():.4f} ± {scores.std():.4f}")
    print(f"  Fold scores: {[f'{s:.4f}' for s in scores]}")


# ── Save models ───────────────────────────────────────────────────────────────
def save_models(results, scaler):
    for name, r in results.items():
        fname = name.lower().replace(" ", "_")
        with open(f"outputs/models/{fname}.pkl", "wb") as f:
            pickle.dump(r["model"], f)
    with open("outputs/models/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    print("\n  ✓ All models and scaler saved to outputs/models/")


# ── Classification reports ────────────────────────────────────────────────────
def print_classification_reports(results, y_test):
    with open("outputs/evaluation/classification_reports.txt", "w") as f:
        for name, r in results.items():
            f.write(f"\n{'='*50}\n{name}\n{'='*50}\n")
            f.write(classification_report(y_test, r["y_pred"],
                                          target_names=["Fail", "Pass"]))
    print("  ✓ Classification reports saved.")


def run_training():
    print("\n=== LOADING DATA ===")
    (X_train, X_test, y_train, y_test,
     X_train_sc, X_test_sc,
     FEATURES, le_machine, le_material, scaler, df) = prepare_data()
    print(f"  Train: {len(X_train):,}  |  Test: {len(X_test):,}")

    results = train_all_models(X_train, X_test, y_train, y_test,
                               X_train_sc, X_test_sc)

    print("\n=== EVALUATION CHARTS ===")
    metrics_df = print_metrics_table(results)
    plot_confusion_matrices(results, y_test)
    plot_roc_curves(results, y_test)
    plot_pr_curves(results, y_test)
    plot_metric_comparison(results)
    print_tree_rules(results, FEATURES)
    print_classification_reports(results, y_test)
    cross_validate_best(results, X_train, y_train, X_train_sc, FEATURES)

    save_models(results, scaler)

    return results, X_train, X_test, y_train, y_test, FEATURES, scaler


if __name__ == "__main__":
    run_training()
