"""
Exploratory Data Analysis
Produces charts saved to outputs/eda/
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

os.makedirs("outputs/eda", exist_ok=True)

PALETTE = {1: "#2ecc71", 0: "#e74c3c"}
PASS_COLOR = "#2ecc71"
FAIL_COLOR = "#e74c3c"

plt.rcParams.update({
    "figure.dpi": 120,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
})


def load_data(path: str = "data/manufacturing_data.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    df["quality_label"] = df["quality_pass"].map({1: "Pass", 0: "Fail"})
    return df


# ── 1. Class balance ─────────────────────────────────────────────────────────
def plot_class_balance(df):
    counts = df["quality_pass"].value_counts().rename({1: "Pass", 0: "Fail"})
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(counts.index, counts.values,
                  color=[PASS_COLOR, FAIL_COLOR], width=0.4, edgecolor="white")
    for bar, v in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 30,
                f"{v}\n({v/len(df):.1%})", ha="center", va="bottom", fontsize=9)
    ax.set_title("Quality Inspection Outcome", fontsize=13, fontweight="bold")
    ax.set_ylabel("Count")
    ax.set_ylim(0, counts.max() * 1.2)
    plt.tight_layout()
    plt.savefig("outputs/eda/01_class_balance.png")
    plt.close()
    print("  ✓ Class balance chart saved.")


# ── 2. Numeric distributions by quality ──────────────────────────────────────
def plot_numeric_distributions(df):
    num_cols = ["temperature", "pressure", "speed",
                "feed_rate", "tool_wear", "material_hardness", "production_time"]
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    axes = axes.flatten()

    for i, col in enumerate(num_cols):
        ax = axes[i]
        for label, color in [("Pass", PASS_COLOR), ("Fail", FAIL_COLOR)]:
            subset = df[df["quality_label"] == label][col]
            ax.hist(subset, bins=35, alpha=0.55, color=color, label=label, density=True)
        ax.set_title(col.replace("_", " ").title(), fontweight="bold")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)

    axes[-1].axis("off")
    fig.suptitle("Feature Distributions: Pass vs Fail", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig("outputs/eda/02_feature_distributions.png", bbox_inches="tight")
    plt.close()
    print("  ✓ Feature distributions chart saved.")


# ── 3. Defect rate per machine ────────────────────────────────────────────────
def plot_defect_by_machine(df):
    machine_stats = (
        df.groupby("machine_id")["quality_pass"]
        .agg(["mean", "count"])
        .rename(columns={"mean": "pass_rate", "count": "total"})
        .reset_index()
    )
    machine_stats["defect_rate"] = 1 - machine_stats["pass_rate"]
    machine_stats = machine_stats.sort_values("defect_rate", ascending=False)

    fig, ax = plt.subplots(figsize=(7, 4))
    colors = [FAIL_COLOR if r > 0.3 else "#f39c12" if r > 0.15 else PASS_COLOR
              for r in machine_stats["defect_rate"]]
    bars = ax.bar(machine_stats["machine_id"], machine_stats["defect_rate"] * 100,
                  color=colors, edgecolor="white", width=0.5)
    for bar, (_, row) in zip(bars, machine_stats.iterrows()):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f"{row['defect_rate']:.1%}\n(n={row['total']})",
                ha="center", va="bottom", fontsize=8.5)
    ax.set_title("Defect Rate by Machine ID", fontsize=13, fontweight="bold")
    ax.set_ylabel("Defect Rate (%)")
    ax.axhline(machine_stats["defect_rate"].mean() * 100,
               color="black", linestyle="--", linewidth=1, label="Average")
    ax.legend()
    plt.tight_layout()
    plt.savefig("outputs/eda/03_defect_by_machine.png")
    plt.close()
    print("  ✓ Defect by machine chart saved.")


# ── 4. Defect rate by material ────────────────────────────────────────────────
def plot_defect_by_material(df):
    mat_stats = (
        df.groupby("material")["quality_pass"]
        .agg(defect_rate=lambda x: 1 - x.mean(), count="count")
        .reset_index()
        .sort_values("defect_rate", ascending=False)
    )

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(mat_stats["material"], mat_stats["defect_rate"] * 100,
                  color=["#3498db", "#e74c3c", "#9b59b6", "#f39c12"][:len(mat_stats)],
                  edgecolor="white", width=0.5)
    for bar, (_, row) in zip(bars, mat_stats.iterrows()):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.3,
                f"{row['defect_rate']:.1%}", ha="center", va="bottom", fontsize=9)
    ax.set_title("Defect Rate by Material Type", fontsize=13, fontweight="bold")
    ax.set_ylabel("Defect Rate (%)")
    plt.tight_layout()
    plt.savefig("outputs/eda/04_defect_by_material.png")
    plt.close()
    print("  ✓ Defect by material chart saved.")


# ── 5. Tool wear vs defect probability ───────────────────────────────────────
def plot_tool_wear_defect(df):
    df["tool_wear_bin"] = pd.cut(df["tool_wear"], bins=10)
    bin_stats = df.groupby("tool_wear_bin", observed=True)["quality_pass"].agg(
        defect_rate=lambda x: 1 - x.mean(), count="count"
    ).reset_index()
    bin_stats["bin_center"] = bin_stats["tool_wear_bin"].apply(
        lambda x: (x.left + x.right) / 2
    )

    fig, ax1 = plt.subplots(figsize=(8, 4))
    ax2 = ax1.twinx()
    ax1.plot(bin_stats["bin_center"], bin_stats["defect_rate"] * 100,
             color=FAIL_COLOR, marker="o", linewidth=2.5, label="Defect Rate")
    ax2.bar(bin_stats["bin_center"], bin_stats["count"],
            width=8, alpha=0.25, color="steelblue", label="Sample Count")
    ax1.set_xlabel("Tool Wear (%)")
    ax1.set_ylabel("Defect Rate (%)", color=FAIL_COLOR)
    ax2.set_ylabel("Sample Count", color="steelblue")
    ax1.set_title("Tool Wear vs Defect Rate", fontsize=13, fontweight="bold")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
    plt.tight_layout()
    plt.savefig("outputs/eda/05_tool_wear_vs_defect.png")
    plt.close()
    print("  ✓ Tool wear vs defect chart saved.")


# ── 6. Correlation heat-map ───────────────────────────────────────────────────
def plot_correlation_heatmap(df):
    num_df = df[["temperature", "pressure", "speed", "feed_rate",
                 "tool_wear", "material_hardness", "production_time", "quality_pass"]]
    corr = num_df.corr()

    fig, ax = plt.subplots(figsize=(9, 7))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdYlGn",
                center=0, linewidths=0.5, ax=ax,
                annot_kws={"size": 9})
    ax.set_title("Feature Correlation Matrix", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("outputs/eda/06_correlation_heatmap.png")
    plt.close()
    print("  ✓ Correlation heatmap saved.")


# ── 7. Operating condition scatter: Temperature vs Pressure ──────────────────
def plot_operating_conditions(df):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Temperature vs Pressure
    for label, color in [("Pass", PASS_COLOR), ("Fail", FAIL_COLOR)]:
        subset = df[df["quality_label"] == label]
        axes[0].scatter(subset["temperature"], subset["pressure"],
                        alpha=0.18, s=12, color=color, label=label)
    axes[0].axvline(300, color="black", linestyle="--", linewidth=1, alpha=0.6)
    axes[0].axvline(450, color="black", linestyle="--", linewidth=1, alpha=0.6)
    axes[0].axhline(40,  color="gray",  linestyle="--", linewidth=1, alpha=0.6)
    axes[0].axhline(80,  color="gray",  linestyle="--", linewidth=1, alpha=0.6)
    axes[0].set_xlabel("Temperature (°C)")
    axes[0].set_ylabel("Pressure (bar)")
    axes[0].set_title("Temperature vs Pressure\n(dashes = optimal zone)",
                      fontweight="bold")
    axes[0].legend()

    # Speed vs Tool Wear
    for label, color in [("Pass", PASS_COLOR), ("Fail", FAIL_COLOR)]:
        subset = df[df["quality_label"] == label]
        axes[1].scatter(subset["tool_wear"], subset["speed"],
                        alpha=0.18, s=12, color=color, label=label)
    axes[1].axvline(60, color="black", linestyle="--", linewidth=1, alpha=0.6,
                    label="Wear threshold (60%)")
    axes[1].set_xlabel("Tool Wear (%)")
    axes[1].set_ylabel("Speed (RPM)")
    axes[1].set_title("Tool Wear vs Speed", fontweight="bold")
    axes[1].legend()

    plt.suptitle("Operating Conditions: Pass vs Fail", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("outputs/eda/07_operating_conditions.png")
    plt.close()
    print("  ✓ Operating conditions scatter saved.")


# ── 8. Box plots by machine ───────────────────────────────────────────────────
def plot_boxplots_by_machine(df):
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    features = ["tool_wear", "temperature", "speed"]

    for ax, feat in zip(axes, features):
        sns.boxplot(data=df, x="machine_id", y=feat, hue="quality_label",
                    palette={"Pass": PASS_COLOR, "Fail": FAIL_COLOR},
                    ax=ax, linewidth=0.8)
        ax.set_title(feat.replace("_", " ").title() + " by Machine",
                     fontweight="bold")
        ax.set_xlabel("Machine ID")
        ax.legend(title="Quality", fontsize=8)

    plt.suptitle("Process Parameters by Machine ID", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("outputs/eda/08_boxplots_by_machine.png")
    plt.close()
    print("  ✓ Boxplots by machine saved.")


def run_eda():
    print("\n=== EXPLORATORY DATA ANALYSIS ===")
    df = load_data()
    print(f"Dataset: {df.shape[0]:,} rows × {df.shape[1]} cols")
    print(f"Pass: {df['quality_pass'].mean():.1%}  |  Fail: {(1-df['quality_pass'].mean()):.1%}\n")

    print("Generating charts...")
    plot_class_balance(df)
    plot_numeric_distributions(df)
    plot_defect_by_machine(df)
    plot_defect_by_material(df)
    plot_tool_wear_defect(df)
    plot_correlation_heatmap(df)
    plot_operating_conditions(df)
    plot_boxplots_by_machine(df)

    print("\nDescriptive statistics:")
    print(df.describe().round(2).to_string())
    print("\nDefect rate by machine:")
    print(df.groupby("machine_id")["quality_pass"]
          .agg(defect_rate=lambda x: f"{1 - x.mean():.1%}", count="count")
          .to_string())

    print("\n✓ EDA complete – charts saved to outputs/eda/")


if __name__ == "__main__":
    run_eda()
