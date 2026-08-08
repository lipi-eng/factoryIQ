# factoryIQ
# 🏭 FactoryIQ – Manufacturing Quality Prediction

An end-to-end machine learning pipeline that predicts whether a manufactured component will **pass or fail quality inspection** based on real-time process parameters like temperature, pressure, tool wear, speed, and machine ID.

---

## 🎯 Problem Statement

Manufacturing plants produce thousands of components daily. Identifying defective components early — before they reach final inspection — saves cost, reduces waste, and improves throughput. This project builds a predictive model that takes process parameters as input and outputs a **pass/fail prediction with confidence score and explanation**.

---

## 🖥️ Web App

Run the app locally and get a browser UI with 4 pages:

- **Predict Quality** — move sliders, pick a machine, get instant pass/fail with SHAP explanation
- **Data Explorer** — browse the dataset and EDA charts
- **Model Results** — compare all 4 models side by side
- **SHAP Explainability** — understand why the model makes each decision

```bash
streamlit run app.py
```

Then open **http://localhost:8501** in your browser.

---

## 📁 Project Structure

```
FactoryIQ/
│
├── data/
│   └── manufacturing_data.csv     # 5,000 synthetic component records
│
├── outputs/
│   ├── eda/                       # 8 exploratory analysis charts
│   ├── evaluation/                # Model comparison charts + reports
│   ├── explainability/            # SHAP plots + feature ranking
│   └── models/                    # Saved .pkl model files
│
├── data_generator.py              # Synthetic dataset with realistic defect physics
├── eda.py                         # Exploratory data analysis
├── model_training.py              # Train + evaluate all 4 models
├── explainability.py              # SHAP analysis
├── predict.py                     # Single component predictor (CLI)
├── app.py                         # Streamlit web UI
└── main.py                        # Full pipeline runner
```

---

## 🔢 Features

| Feature | Description |
|---|---|
| Temperature (°C) | Process temperature — optimal range 300–450°C |
| Pressure (bar) | Operating pressure — optimal range 40–80 bar |
| Speed (RPM) | Spindle speed |
| Feed Rate (mm/rev) | Material removal rate |
| Tool Wear (%) | % wear on current tool — high risk above 50% |
| Material Hardness (HV) | Hardness of the material being machined |
| Production Time (min) | Time taken to produce the component |
| Machine ID | Which machine produced the component (M1–M5) |
| Material Type | Steel, Aluminium, Titanium, Copper |

---

## 🤖 Models

| Model | ROC-AUC | F1 | Accuracy |
|---|---|---|---|
| Logistic Regression | 0.651 | 0.676 | 0.621 |
| Decision Tree | 0.678 | 0.713 | 0.661 |
| **Random Forest** | **0.685** | 0.697 | 0.643 |
| XGBoost | 0.669 | **0.750** | 0.667 |

- **Random Forest** wins on ROC-AUC — best probabilistic ranking
- **XGBoost** wins on F1 — best at catching actual failures

---

## 🔍 Key Findings

- **Machine ID is the #1 predictor** — M5 has a 60% defect rate vs 28% for M1. The problem is in equipment, not process settings.
- **Tool wear above 50%** exponentially increases defect probability — schedule replacement proactively.
- **Temperature outside 300–450°C** and **pressure outside 40–80 bar** are the main process-level risk factors.
- **Titanium** has the highest defect rate among materials due to machining difficulty.

---

## 📊 SHAP Feature Ranking

| Rank | Feature | SHAP Value |
|---|---|---|
| 1 | Machine ID | 0.507 |
| 2 | Material Hardness | 0.306 |
| 3 | Tool Wear (%) | 0.300 |
| 4 | Temperature (°C) | 0.257 |
| 5 | Feed Rate (mm/rev) | 0.185 |
| 6 | Pressure (bar) | 0.171 |
| 7 | Production Time | 0.138 |
| 8 | Speed (RPM) | 0.119 |
| 9 | Material Type | 0.073 |

---

## 🚀 Getting Started

### 1. Clone the repo
```bash
git clone https://github.com/your-username/FactoryIQ.git
cd FactoryIQ
```

### 2. Install dependencies
```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost shap streamlit pillow
```

> **macOS users:** XGBoost requires OpenMP. Run `brew install libomp` if you get a library error.

### 3. Run the full pipeline
Generates the dataset, trains all models, and produces all charts.
```bash
python main.py
```

### 4. Launch the web app
```bash
streamlit run app.py
```

### 5. Predict a single component (CLI)
```bash
# Interactive — enter values yourself
python predict.py

# Demo with 3 preset examples
python predict.py --demo
```

---

## 🛠️ Tech Stack

| Library | Purpose |
|---|---|
| `scikit-learn` | Logistic Regression, Decision Tree, Random Forest, preprocessing, metrics |
| `xgboost` | XGBoost classifier |
| `shap` | Model explainability |
| `pandas` | Data manipulation |
| `numpy` | Numerical operations |
| `matplotlib` / `seaborn` | Visualizations |
| `streamlit` | Web UI |
| `pickle` | Model serialization |

---

## 📈 Output Files

After running `main.py`, the following are generated:

**EDA** (`outputs/eda/`)
- Class balance, feature distributions, defect by machine, defect by material, tool wear vs defect rate, correlation heatmap, operating condition scatters, boxplots by machine

**Evaluation** (`outputs/evaluation/`)
- Metrics summary CSV, confusion matrices, ROC curves, PR curves, model comparison bar chart, decision tree rules, classification reports

**Explainability** (`outputs/explainability/`)
- SHAP beeswarm, SHAP bar, SHAP dependence plots, SHAP waterfall (pass + fail examples), interaction heatmap, feature ranking CSV

**Models** (`outputs/models/`)
- `random_forest.pkl`, `xgboost.pkl`, `decision_tree.pkl`, `logistic_regression.pkl`, `scaler.pkl`

---

## 💡 Future Improvements

- Connect to real sensor data via REST API or database
- Add batch prediction — upload a CSV, get predictions for all rows
- Set up automated retraining when new labeled data arrives
- Deploy to cloud (AWS / GCP / Azure)
- Add real-time alerting when process parameters drift into high-risk zones

---

