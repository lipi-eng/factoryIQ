"""
FactoryIQ – Manufacturing Quality Prediction Pipeline
=====================================================
Runs the full pipeline end-to-end:
  1. Generate synthetic manufacturing data
  2. Exploratory data analysis
  3. Model training (LR, DT, RF, XGBoost)
  4. Evaluation and comparison
  5. SHAP explainability

Usage:  python main.py
"""

import os
import time

# Ensure output folders exist
os.makedirs("data", exist_ok=True)
os.makedirs("outputs/eda", exist_ok=True)
os.makedirs("outputs/models", exist_ok=True)
os.makedirs("outputs/evaluation", exist_ok=True)
os.makedirs("outputs/explainability", exist_ok=True)

BANNER = """
╔══════════════════════════════════════════════════════════╗
║           FactoryIQ – Manufacturing QC Predictor         ║
╚══════════════════════════════════════════════════════════╝
"""


def step(title: str):
    print(f"\n{'─'*60}")
    print(f"  {title}")
    print(f"{'─'*60}")


def main():
    t0 = time.time()
    print(BANNER)

    # ── Step 1: Generate data ─────────────────────────────────────────────────
    step("STEP 1/4 │ Generating manufacturing dataset")
    from data_generator import generate_manufacturing_data
    df = generate_manufacturing_data(n_samples=5000)
    df.to_csv("data/manufacturing_data.csv", index=False)
    print(f"  Rows: {len(df):,}  |  Features: {df.shape[1]-1}  |  "
          f"Pass rate: {df['quality_pass'].mean():.1%}  |  "
          f"Fail rate: {(1-df['quality_pass'].mean()):.1%}")
    print("  Saved → data/manufacturing_data.csv")

    # ── Step 2: EDA ───────────────────────────────────────────────────────────
    step("STEP 2/4 │ Exploratory Data Analysis")
    from eda import run_eda
    run_eda()

    # ── Step 3: Train & evaluate models ──────────────────────────────────────
    step("STEP 3/4 │ Model Training & Evaluation")
    from model_training import run_training
    results, X_train, X_test, y_train, y_test, features, scaler = run_training()

    # ── Step 4: SHAP explainability ───────────────────────────────────────────
    step("STEP 4/4 │ SHAP Explainability")
    from explainability import run_explainability
    run_explainability()

    # ── Final summary ─────────────────────────────────────────────────────────
    elapsed = time.time() - t0
    print(f"\n{'═'*60}")
    print("  PIPELINE COMPLETE")
    print(f"{'═'*60}")
    print(f"  Total runtime: {elapsed:.1f}s\n")

    print("  Output files:")
    for root, dirs, files in os.walk("outputs"):
        dirs.sort()
        for f in sorted(files):
            path = os.path.join(root, f)
            size = os.path.getsize(path)
            print(f"    {path:<55}  {size/1024:>6.1f} KB")

    print(f"\n  Best model by ROC-AUC:")
    best = max(results.items(), key=lambda kv: kv[1]["ROC-AUC"])
    name, r = best
    print(f"    {name}")
    print(f"      Accuracy  : {r['Accuracy']:.4f}")
    print(f"      F1        : {r['F1']:.4f}")
    print(f"      ROC-AUC   : {r['ROC-AUC']:.4f}")
    print(f"      Avg-PR    : {r['Avg-PR']:.4f}")
    print()


if __name__ == "__main__":
    main()
