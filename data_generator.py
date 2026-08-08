"""
Manufacturing Dataset Generator
Generates synthetic but realistic manufacturing data with known relationships
between process parameters and quality outcomes.
"""

import numpy as np
import pandas as pd

np.random.seed(42)

def generate_manufacturing_data(n_samples: int = 5000) -> pd.DataFrame:
    """
    Generate synthetic manufacturing data with realistic defect-causing relationships.

    Defect probability is driven by:
      - High tool wear (>70%) strongly increases defects
      - Temperature outside optimal range (300-450°C) increases defects
      - Pressure outside optimal range (40-80 bar) increases defects
      - High speed on old machines increases defects
      - Specific machines (M3, M5) have higher baseline defect rates
    """
    n = n_samples

    # --- Machine IDs ---
    machines = ["M1", "M2", "M3", "M4", "M5"]
    machine_weights = [0.25, 0.25, 0.20, 0.20, 0.10]   # M3 & M5 are problem machines
    machine_id = np.random.choice(machines, size=n, p=machine_weights)

    # --- Numeric process parameters ---
    temperature   = np.random.normal(380, 60, n).clip(200, 600)    # °C
    pressure      = np.random.normal(60, 15, n).clip(20, 120)      # bar
    speed         = np.random.normal(1500, 300, n).clip(500, 3000) # RPM
    feed_rate     = np.random.normal(0.25, 0.08, n).clip(0.05, 0.6)# mm/rev
    tool_wear     = np.random.beta(2, 5, n) * 100                   # 0-100%
    production_time = np.random.exponential(45, n).clip(5, 180)    # minutes

    # --- Material properties (categorical + numeric) ---
    material_types = ["Steel", "Aluminium", "Titanium", "Copper"]
    material_weights = [0.40, 0.30, 0.20, 0.10]
    material = np.random.choice(material_types, size=n, p=material_weights)

    # Material hardness index (higher = harder to machine)
    hardness_map = {"Steel": 200, "Aluminium": 80, "Titanium": 340, "Copper": 120}
    material_hardness = np.array([hardness_map[m] for m in material], dtype=float)
    material_hardness += np.random.normal(0, 15, n)   # add noise

    # ----------------------------------------------------------------
    # Build defect probability with realistic non-linear relationships
    # ----------------------------------------------------------------
    defect_score = np.zeros(n)

    # Tool wear: strong exponential risk above 50%
    defect_score += np.where(tool_wear > 50,
                             0.04 * (tool_wear - 50),
                             0.0)
    # Even moderate wear adds a small baseline
    defect_score += 0.005 * tool_wear

    # Temperature: penalty outside [300, 450]
    temp_low  = np.maximum(300 - temperature, 0)
    temp_high = np.maximum(temperature - 450, 0)
    defect_score += 0.012 * (temp_low + temp_high)

    # Pressure: penalty outside [40, 80]
    press_low  = np.maximum(40 - pressure, 0)
    press_high = np.maximum(pressure - 80, 0)
    defect_score += 0.015 * (press_low + press_high)

    # High speed + worn tool interaction (multiplicative)
    defect_score += 0.0008 * np.maximum(speed - 1800, 0) * (tool_wear / 100)

    # Material hardness: titanium/high-hardness harder to machine cleanly
    defect_score += 0.003 * np.maximum(material_hardness - 150, 0)

    # Machine baseline defect rates (wider spread)
    machine_bias = {"M1": 0.0, "M2": 0.08, "M3": 0.55, "M4": 0.20, "M5": 0.70}
    defect_score += np.array([machine_bias[m] for m in machine_id])

    # Feed rate: aggressive feed rate increases defects
    defect_score += 2.0 * np.maximum(feed_rate - 0.40, 0)

    # Production time: very short runs (cold start) also risky
    defect_score += 0.008 * np.maximum(15 - production_time, 0)

    # Sigmoid to convert score → probability
    prob_defect = 1 / (1 + np.exp(-1.8 * (defect_score - 1.0)))
    prob_defect = prob_defect.clip(0.03, 0.95)

    # Sample binary quality outcome (1 = PASS, 0 = FAIL)
    quality_pass = (np.random.uniform(0, 1, n) > prob_defect).astype(int)

    df = pd.DataFrame({
        "machine_id":        machine_id,
        "temperature":       temperature.round(2),
        "pressure":          pressure.round(2),
        "speed":             speed.round(1),
        "feed_rate":         feed_rate.round(4),
        "tool_wear":         tool_wear.round(2),
        "material":          material,
        "material_hardness": material_hardness.round(1),
        "production_time":   production_time.round(1),
        "quality_pass":      quality_pass,
    })

    return df


if __name__ == "__main__":
    df = generate_manufacturing_data(5000)
    df.to_csv("data/manufacturing_data.csv", index=False)
    print(f"Dataset saved: {df.shape[0]} rows x {df.shape[1]} cols")
    print(f"Pass rate : {df['quality_pass'].mean():.2%}")
    print(f"Fail rate : {(1 - df['quality_pass'].mean()):.2%}")
    print(df.head())
