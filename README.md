# Activated Carbon Adsorption Capacity ($q_e$) Predictor & Optimizer

An end-to-end, leakage-free **Materials Informatics & Machine Learning** pipeline and interactive **Streamlit** decision-support tool for predicting and interpreting equilibrium water-pollutant adsorption capacity ($q_e$, mg/g) onto activated carbon across heavy metals (**Pb(II)**, **Cd(II)**) and organic dyes (**Methylene Blue**, **Congo Red**).

**Tech Stack:** `Python` · `scikit-learn` · `SHAP` · `Streamlit` · `Pandas` · `NumPy` · `Matplotlib` · `Seaborn` · `Joblib`

---

## Why This Project?

Screening custom or biomass-derived activated carbons for industrial wastewater treatment typically requires weeks of trial-and-error batch experiments and analytical testing. Classical isotherms (Langmuir, Freundlich) only fit data *after* experiments are completed, while many published ML adsorption studies suffer from **target leakage** (including post-adsorption equilibrium concentration $C_e$) or **random-split leakage** (splitting rows from the same study across train and test sets).

This project addresses both challenges by:
1. Harmonizing **32 peer-reviewed studies** (`487` unique observations, `74` carbon precursors) into a reproducible, mass-balance-audited dataset.
2. Enforcing strict **pre-experiment-only features** (`Ce_mgL` excluded) and **paper-grouped cross-validation (`GroupKFold`)** alongside standard 5-fold CV to quantify true unseen-study generalization.
3. Delivering an interactive **Streamlit screening & operating-window optimizer** with out-of-domain warnings and **SHAP** physical interpretability.

---

## Dataset & Feature Engineering

| Component | Details |
| :--- | :--- |
| **Curated Corpus** | `39` studies screened; `32` included (`487` unique rows across `MB` = 212, `Pb` = 102, `Cd` = 91, `CR` = 82) |
| **Target Variable** | Equilibrium adsorption capacity `qe_mgg` (`0.25` to `1,998.10 mg/g`, strongly right-skewed) |
| **Leakage Guardrail** | `Ce_mgL` strictly excluded from modeling; used solely for mass-balance QC (`286/291` complete rows within `2.0 mg/g`) |
| **Data Audit Trail** | `26` `"4.0 approx."` `pH_pzc` entries and `46` `pH` intervals parsed with explicit audit flags; `1` true duplicate removed |
| **Domain Features** | `pollutant`, `pollutant_class` (`Metal`/`Dye`), `precursor_family` (`4` groups), `activation_route`, `pH - pH_pzc` (electrostatic charge delta), `BET / pore_vol`, and `log1p(C0 / dose)` (pre-experiment theoretical uptake ceiling) |
| **Non-Negative Target** | Trained in `log1p(qe)` space via `TransformedTargetRegressor`, eliminating all negative predictions (`0` vs. `164` for raw OLS) |

---

## Benchmark Results

### 1. 7-Model Dual-Validation Comparison

Every model is evaluated inside leakage-free `scikit-learn` pipelines under both **Row-wise 5-Fold CV** (interpolation on seen carbons) and **Paper-Grouped 5-Fold `GroupKFold`** (generalization to unseen studies):

| Model | Random 5-Fold `R²` | Random `MAE` (mg/g) | GroupKFold `R²` | GroupKFold `R²_log` | GroupKFold `MedAE` (mg/g) | GroupKFold `RMSE` (mg/g) | Neg. Preds |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Extra Trees (Log-Target)** | **0.970** | **28.15** | **0.179** | 0.458 | 42.55 | 279.29 | 0 |
| **HistGradientBoosting (Log-Target)** | 0.963 | 32.21 | 0.121 | **0.496** | 38.66 | **275.45** | 0 |
| **Random Forest (Log-Target)** | 0.959 | 33.25 | 0.178 | 0.427 | 51.48 | 283.05 | 0 |
| **SVR - RBF Kernel (Log-Target)** | 0.963 | 32.34 | -0.392 | 0.167 | 38.87 | 329.74 | 0 |
| **MLP Neural Net (Log-Target)** | 0.908 | 45.25 | -3.622 | -0.105 | **31.53** | 708.82 | 0 |
| **Ridge Regression (Log-Target)** | 0.496 | 111.92 | -1.575 | 0.273 | 35.87 | 532.67 | 0 |
| **Linear Regression (Raw Baseline)** | 0.693 | 146.47 | -26.182 | -1.285 | 172.14 | 843.67 | 164 |

### 2. Tuned Top-3 Ensembles (`RandomizedSearchCV` on `GroupKFold` RMSE)

| Tuned Model | Random `R²` | Random `MAE` (mg/g) | GroupKFold `R²_log` | GroupKFold `MedAE` (mg/g) | GroupKFold `RMSE` (mg/g) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Tuned HistGradientBoosting** *(Deployed)* | **0.970** | 28.95 | **0.502** | **37.34** | **271.44** |
| **Tuned Extra Trees** | 0.966 | **28.86** | 0.486 | 39.21 | 276.06 |
| **Tuned Random Forest** | 0.961 | 31.55 | 0.477 | 46.04 | 274.62 |

### 3. Per-Pollutant Performance (`Tuned HistGradientBoosting`)

| Pollutant | Rows | Studies | Median `qe` (mg/g) | Random `R²` | Random `MAE` | GroupKFold `R²` | GroupKFold `R²_log` | GroupKFold `MedAE` (mg/g) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pb(II)** | 102 | 9 | 14.17 | 0.820 | 7.98 | 0.234 | **0.748** | **3.00** |
| **Cd(II)** | 91 | 9 | 12.48 | 0.947 | 13.80 | -0.105 | 0.141 | **3.49** |
| **Methylene Blue (MB)** | 212 | 14 | 160.05 | 0.833 | 34.56 | **0.463** | 0.270 | 72.82 |
| **Congo Red (CR)** | 82 | 6 | 135.00 | 0.983 | 57.47 | -0.423 | -0.371 | 100.33 |

### 4. Physical Interpretability (SHAP & Permutation Importance)
Global feature attribution confirms physically consistent adsorption drivers: **`dose_gL`** (`0.748`), **`BET_m2g`** (`0.472`), **`log_C0_over_dose`** (`0.423`), **`pore_vol_cm3g`** (`0.191`), **`C0_mgL`** (`0.181`), **`pH_pzc`** (`0.119`), and **`pH_minus_pHpzc`** (`0.096`).





---

## Repository Structure

```text
.
├── app.py                                   # 4-tab Streamlit predictor & condition optimizer
├── adsorption_endterm_ml_pipeline_v2.ipynb  # Full data cleaning, CV, tuning & SHAP notebook
├── CompilationData.xlsx                     # Compiled 18-column literature dataset
├── master_data_template.xlsx                # Literature screening log & data dictionary
├── requirements.txt                         # Python dependencies
├── run_app.bat                              # Windows one-click launcher
└── endterm_outputs/                         # Exported model bundle, CSV metrics & 300 dpi figures
    ├── best_adsorption_model.joblib
    ├── adsorption_clean_18col_master.csv
    ├── model_benchmark_results.csv
    ├── tuned_model_comparison.csv
    ├── per_pollutant_metrics.csv
    ├── oof_predictions_best_model.csv
    ├── permutation_importance.csv
    └── fig1..fig6 (*.png)
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Launch the interactive Streamlit app
streamlit run app.py
```

### Interactive App Capabilities
* **Single-Experiment Predictor:** Estimates $q_e$ and implied removal efficiency from pre-experiment descriptors, surfaces electrostatic charge guidance ($\text{pH} - \text{pH}_{\text{pzc}}$), flags out-of-domain inputs, and renders live local SHAP feature contributions.
* **Operating-Window Optimizer:** Runs 1D sensitivity curves (`pH`, `dose`, `C0`, `BET`, `temp`) and 2D screening heatmaps with CSV export.
* **Model Benchmarks & SHAP Audit:** Displays full cross-validation tables, parity diagnostics, permutation importance, and SHAP beeswarm/dependence plots.