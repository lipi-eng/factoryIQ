"""
FactoryIQ – Single Component Quality Predictor
================================================
Give it the process parameters for one component,
get back a pass/fail prediction with confidence score
and a SHAP explanation of why.

Usage:
    python predict.py                        # interactive prompts
    python predict.py --demo                 # run 3 preset examples
"""

import argparse
import pickle
import warnings
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
import os

warnings.filterwarnings("ignore")
os.makedirs("outputs/predictions", exist_ok=True)

# ── Feature metadata ──────────────────────────────────────────────────────────
FEATURES = [
    "temperature", "pressure", "speed", "feed_rate",
    "tool_wear", "material_hardness", "production_time",
    "machine_enc", "material_enc",
]

FEATURE_LABELS = {
    "temperature":       "Temperature (°C)       [optimal: 300–450]",
    "pressure":          "Pressure (bar)          [optimal: 40–80]",
    "speed":             "Speed (RPM)             [typical: 500–3000]",
    "feed_rate":         "Feed Rate (mm/rev)      [typical: 0.05–0.60]",
    "tool_wear":         "Tool Wear (%)           [risk above 50%]",
    "material_hardness": "Material Hardness (HV)  [Steel~200, Al~80, Ti~340]",
    "production_time":   "Production Time (min)   [typical: 5–180]",
}

MACHINES  = ["M1", "M2", "M3", "M4", "M5"]
MATERIALS = ["Aluminium", "Copper", "Steel", "Titanium"]   # sorted = LabelEncoder order

NICE_NAMES = [
    "Temperature (°C)", "Pressure (bar)", "Speed (RPM)",
    "Feed Rate (mm/rev)", "Tool Wear (%)", "Material Hardness",
    "Production Time (min)", "Machine ID", "Material Type",
]

# Machine defect context for user-friendly output
MACHINE_CONTEXT = {
    "M1": "lowest defect rate (~28%)",
    "M2": "low defect rate (~30%)",
    "M3": "high defect rate (~52%) — inspect this machine",
    "M4": "moderate defect rate (~39%)",
    "M5": "highest defect rate (~60%) — flag for maintenance",
}


# ── Load models ───────────────────────────────────────────────────────────────
def load_models():
    with open("outputs/models/random_forest.pkl", "rb") as f:
        rf = pickle.load(f)
    with open("outputs/models/xgboost.pkl", "rb") as f:
        xgb = pickle.load(f)
    with open("outputs/models/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    return rf, xgb, scaler


# ── Encode a single input row ─────────────────────────────────────────────────
def encode(machine: str, material: str) -> tuple[int, int]:
    machine_enc  = MACHINES.index(machine)
    material_enc = MATERIALS.index(material)
    return machine_enc, material_enc


# ── Run prediction ────────────────────────────────────────────────────────────
def predict(params: dict, rf, xgb, scaler, save_shap: bool = True) -> dict:
    machine_enc, material_enc = encode(params["machine_id"], params["material"])

    row = np.array([[
        params["temperature"],
        params["pressure"],
        params["speed"],
        params["feed_rate"],
        params["tool_wear"],
        params["material_hardness"],
        params["production_time"],
        machine_enc,
        material_enc,
    ]])

    row_df = pd.DataFrame(row, columns=FEATURES)

    # Both models vote
    rf_prob  = rf.predict_proba(row)[0][1]
    xgb_prob = xgb.predict_proba(row)[0][1]
    avg_prob = (rf_prob + xgb_prob) / 2

    verdict     = "PASS ✅" if avg_prob >= 0.5 else "FAIL ❌"
    confidence  = avg_prob if avg_prob >= 0.5 else 1 - avg_prob

    # SHAP explanation (XGBoost)
    explainer   = shap.TreeExplainer(xgb)
    shap_vals   = explainer(row_df)
    shap_series = pd.Series(shap_vals.values[0], index=NICE_NAMES)

    if save_shap:
        _save_shap_waterfall(shap_vals, row_df, verdict)

    return {
        "verdict":    verdict,
        "pass_prob":  avg_prob,
        "confidence": confidence,
        "rf_prob":    rf_prob,
        "xgb_prob":   xgb_prob,
        "shap":       shap_series,
    }


def _save_shap_waterfall(shap_vals, row_df, verdict):
    exp = shap.Explanation(
        values        = shap_vals.values[0],
        base_values   = shap_vals.base_values[0],
        data          = row_df.iloc[0].values,
        feature_names = NICE_NAMES,
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    shap.waterfall_plot(exp, max_display=9, show=False)
    label = verdict.split()[0].lower()
    plt.title(f"SHAP Explanation – Predicted {verdict}", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"outputs/predictions/shap_{label}.png", bbox_inches="tight")
    plt.close()


# ── Pretty print result ───────────────────────────────────────────────────────
def print_result(params: dict, result: dict):
    print("\n" + "═" * 55)
    print("  PREDICTION RESULT")
    print("═" * 55)
    print(f"  Outcome     : {result['verdict']}")
    print(f"  Pass prob   : {result['pass_prob']:.1%}  "
          f"(RF={result['rf_prob']:.1%}, XGB={result['xgb_prob']:.1%})")
    print(f"  Confidence  : {result['confidence']:.1%}")
    print(f"  Machine     : {params['machine_id']}  — {MACHINE_CONTEXT[params['machine_id']]}")

    print("\n  Top contributing factors (SHAP):")
    shap_sorted = result["shap"].abs().sort_values(ascending=False)
    for feat in shap_sorted.index[:5]:
        val  = result["shap"][feat]
        sign = "↑ increases pass" if val > 0 else "↓ increases fail risk"
        print(f"    {feat:<25}  {val:+.4f}  ({sign})")

    print(f"\n  SHAP waterfall chart saved → outputs/predictions/")
    print("═" * 55)


# ── Interactive input ─────────────────────────────────────────────────────────
def get_input_interactive() -> dict:
    print("\n" + "─" * 55)
    print("  FactoryIQ – Enter component parameters")
    print("─" * 55)

    def ask(prompt, cast, lo, hi):
        while True:
            try:
                v = cast(input(f"  {prompt}: ").strip())
                if not (lo <= v <= hi):
                    print(f"    ⚠  Please enter a value between {lo} and {hi}")
                    continue
                return v
            except ValueError:
                print("    ⚠  Invalid input, try again.")

    def ask_choice(prompt, choices):
        print(f"  {prompt}")
        for i, c in enumerate(choices, 1):
            print(f"    {i}. {c}")
        while True:
            try:
                idx = int(input("  Choice (number): ").strip()) - 1
                if 0 <= idx < len(choices):
                    return choices[idx]
            except ValueError:
                pass
            print("    ⚠  Enter a valid number.")

    temperature      = ask(FEATURE_LABELS["temperature"],       float, 200, 600)
    pressure         = ask(FEATURE_LABELS["pressure"],          float, 20,  120)
    speed            = ask(FEATURE_LABELS["speed"],             float, 500, 3000)
    feed_rate        = ask(FEATURE_LABELS["feed_rate"],         float, 0.05, 0.6)
    tool_wear        = ask(FEATURE_LABELS["tool_wear"],         float, 0,   100)
    material_hardness = ask(FEATURE_LABELS["material_hardness"],float, 30,  450)
    production_time  = ask(FEATURE_LABELS["production_time"],   float, 5,   180)
    machine_id       = ask_choice("Machine ID:", MACHINES)
    material         = ask_choice("Material:",   MATERIALS)

    return dict(
        temperature=temperature, pressure=pressure, speed=speed,
        feed_rate=feed_rate, tool_wear=tool_wear,
        material_hardness=material_hardness,
        production_time=production_time,
        machine_id=machine_id, material=material,
    )


# ── Demo examples ─────────────────────────────────────────────────────────────
DEMO_CASES = [
    {
        "label": "Healthy component on M1 — expect PASS",
        "params": dict(temperature=380, pressure=60, speed=1500, feed_rate=0.25,
                       tool_wear=20, material_hardness=200, production_time=45,
                       machine_id="M1", material="Steel"),
    },
    {
        "label": "Worn tool + M5 (bad machine) — expect FAIL",
        "params": dict(temperature=510, pressure=95, speed=2400, feed_rate=0.48,
                       tool_wear=78, material_hardness=340, production_time=12,
                       machine_id="M5", material="Titanium"),
    },
    {
        "label": "Borderline: moderate wear on M3 — uncertain",
        "params": dict(temperature=420, pressure=72, speed=1700, feed_rate=0.30,
                       tool_wear=55, material_hardness=220, production_time=35,
                       machine_id="M3", material="Steel"),
    },
]


def run_demo(rf, xgb, scaler):
    print("\n=== DEMO: 3 preset component scenarios ===")
    for i, case in enumerate(DEMO_CASES, 1):
        print(f"\n[{i}/3] {case['label']}")
        p = case["params"]
        print(f"       Machine={p['machine_id']}  Material={p['material']}  "
              f"Tool Wear={p['tool_wear']}%  Temp={p['temperature']}°C")
        result = predict(p, rf, xgb, scaler, save_shap=(i == 1))
        print_result(p, result)


# ── Entry point ───────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="FactoryIQ Quality Predictor")
    parser.add_argument("--demo", action="store_true",
                        help="Run 3 preset demo examples instead of interactive input")
    args = parser.parse_args()

    print("\n╔══════════════════════════════════════════╗")
    print("║   FactoryIQ – Quality Pass/Fail Predictor ║")
    print("╚══════════════════════════════════════════╝")

    rf, xgb, scaler = load_models()

    if args.demo:
        run_demo(rf, xgb, scaler)
    else:
        params = get_input_interactive()
        result = predict(params, rf, xgb, scaler)
        print_result(params, result)


if __name__ == "__main__":
    main()
