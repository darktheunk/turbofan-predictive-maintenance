# Predictive Maintenance of Turbofan Engines Through Multivariate Sensor Data Analysis

Predicting the **Remaining Useful Life (RUL)** of turbofan engines from multivariate sensor time series, using the NASA C-MAPSS **FD001** subset.

**Status:** Model development, the 18-configuration hyperparameter bake-off, official test evaluation, SHAP explainability, reusable CPU inference and the five-page **Turbofan Health Monitor** Streamlit prototype are implemented. Backend integration checks passed locally, as reported in the project workflow. The academic report, bake-off spreadsheet and project poster are separate submission deliverables.

**Experimental coverage:** 6 regression algorithms × 3 configurations × 5 engine-grouped folds = 90 fold-level evaluations (30 original + 60 additional fits). XGBoost Trial 1 remains the best tested configuration, and the original frozen model is retained.

| Final model | Grouped CV MAE | Official test MAE | Official test RMSE | Official NASA score |
|---|---:|---:|---:|---:|
| XGBoost (29 features) | 7.843 | 9.12 | 11.94 | 220.4 |

MAE and RMSE are measured in operating cycles. The official test predictions were generated for the frozen model; the test-label range was known during validation protocol design, so complete test isolation is not claimed.

**Scope:** Traditional supervised machine learning regression; academic demonstration, not a certified aircraft maintenance system.

## Quick start — Turbofan Health Monitor

Run the interactive prototype with the saved model; no GPU or model retraining is required. Clone the repository if you do not already have a local copy:

```bash
git clone https://github.com/darktheunk/turbofan-predictive-maintenance.git
cd turbofan-predictive-maintenance
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -r prototype/requirements.txt
python -m pip check
```

If you already have the project's working environment, activate it instead of creating another one. Preserve the notebook ML package versions where possible.

From the repository root:

```bash
python prototype/verify_backend.py
cd prototype
python -m streamlit run app.py --server.address 127.0.0.1
```

Open **http://localhost:8501**. Launching from `prototype/` ensures Streamlit picks up the local light theme (`.streamlit/config.toml`). The app uses an ivory, beige, white and crimson palette. Stop it with Ctrl+C.

The quick start assumes the saved model, frozen configurations, sample CSVs and evaluation exports are available. See [prototype artifacts and troubleshooting](#73-prototype-artifacts-and-troubleshooting) if any are missing. The original NASA raw dataset is not required for inference using already-exported demo inputs.

## Contents

- [Problem](#1-problem)
- [Dataset](#2-dataset)
- [Repository structure](#3-repository-structure)
- [Setup](#4-setup-fedora-linux)
- [Method](#5-method)
- [Experimental results](#6-experimental-results)
  - [18-configuration hyperparameter bake-off](#supplementary-hyperparameter-bake-off-18-configurations)
- [Inference pipeline](#7-inference-pipeline)
  - [Interactive prototype](#71-interactive-streamlit-prototype)
  - [Demonstration](#72-demonstration-workflow)
  - [Prototype artifacts and troubleshooting](#73-prototype-artifacts-and-troubleshooting)
- [Limitations](#8-limitations-and-caveats)
- [Future work](#9-future-work)
- [Team](#10-team)
- [Reproducibility](#11-reproducibility)
- [Reference](#12-reference)

---

## 1. Problem

RUL is the number of operating cycles an engine has left before it fails. Predicting it lets maintenance be planned before a failure, which reduces unexpected downtime and cost.

Given the sensor readings of an engine up to some cycle, predict how many cycles remain.

Objectives are to investigate sensor degradation, construct causal temporal features, compare six traditional regression models with three configurations each on engine-disjoint folds, evaluate a frozen model, explain its predictions and provide a reusable inference interface.

```mermaid
flowchart TD
    A[FD001 sensor histories] --> B[Quality checks and sensor selection]
    B --> C[Trailing temporal features]
    C --> D[Engine-grouped cross-validation]
    D --> E[Frozen XGBoost model]
    D --> I[18-configuration supplementary bake-off]
    I --> J[Original configuration confirmed]
    E --> F[Official test evaluation]
    E --> G[SHAP and diagnostic analysis]
    E --> H[CPU inference from CSV or DataFrame]
    H --> K[Streamlit prototype]
    I --> K
    F --> K
    G --> K
```

## 2. Dataset

NASA C-MAPSS (Commercial Modular Aero-Propulsion System Simulation), subset **FD001**, from the NASA Prognostics Center of Excellence data repository. Reference: A. Saxena and K. Goebel, "Turbofan Engine Degradation Simulation Data Set", NASA Ames Prognostics Data Repository, 2008.

| Property | FD001 |
|---|---|
| Training engines (run to failure) | 100 |
| Test engines (cut off before failure) | 100 |
| Operating conditions | 1 |
| Fault modes | 1 |
| Training rows | 20,631 |
| Test rows | 13,096 |

Files in `data/raw/` (never modified, set read-only): `train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt`.

Each row is one engine at one cycle with 26 columns: `unit`, `cycle`, `setting_1..3`, `sensor_1..21`. The files have no header and are whitespace-separated. `RUL_FD001.txt` holds the true RUL at each test engine's last observed cycle, one value per engine in engine order.

Training RUL is computed as `max cycle of the engine - current cycle`.

## 3. Repository structure

```text
turbofan-predictive-maintenance/
├── data/
│   ├── raw/                          # Obtain FD001 separately
│   └── processed/
│       ├── train_with_rul.csv          # Generated locally
│       ├── train_engineered.csv        # Historical features
│       ├── train_final_features.csv    # Final features
│       ├── preprocessing_config.json
│       └── final_feature_config.json
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_exploratory_data_analysis.ipynb
│   ├── 03_data_preprocessing.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_model_training.ipynb
│   ├── 06_model_evaluation.ipynb
│   └── 07_inference_pipeline.ipynb
├── models/
│   ├── xgb_final.json
│   ├── model_config.json
│   └── SHA256SUMS
├── prototype/
│   ├── app.py                         # Five pages, charts and historical replay
│   ├── inference.py                   # Notebook 07 backend; CPU inference
│   ├── verify_backend.py              # Prediction parity checks
│   ├── requirements.txt              # Prototype dependencies
│   └── .streamlit/
│       └── config.toml                # Light crimson / beige theme
├── results/
│   ├── figures/
│   │   └── bakeoff/                  # Supplementary comparison plots
│   ├── bakeoff/
│   │   ├── *_folds.csv                # Per-algorithm fold exports
│   │   ├── *_summary.csv              # Per-algorithm trial summaries
│   │   ├── all_configurations_folds.csv
│   │   ├── all_configurations_summary.csv
│   │   ├── best_model_leaderboard.csv
│   │   └── hyperparameter_improvement.csv
│   ├── inference/
│   │   ├── samples/
│   │   │   ├── single_engine_input.csv
│   │   │   ├── batch_engine_input.csv
│   │   │   └── input_template.csv
│   │   ├── single_engine_predictions.csv
│   │   ├── batch_engine_predictions.csv
│   │   ├── engine_trajectory_predictions.csv
│   │   └── validation_test_report.csv
│   ├── model_comparison.csv
│   ├── model_comparison_folds.csv
│   ├── test_predictions_final.csv
│   ├── test_metrics_final.json
│   ├── shap_feature_importance.csv
│   ├── environment.json
│   └── reproducibility_report.json
├── requirements.txt
├── requirements-lock.txt
├── .gitignore
└── README.md
```

Historical experiment tables are also retained in `results/`. The consolidated bake-off CSVs and comparison plots shown above are generated by the final supplementary cells in notebook 05; run those cells if the outputs are not yet present locally. Bulk raw and generated training datasets are excluded from new Git tracking under the project's intended tracking policy. The small demo and result CSVs needed by the prototype are exceptions to check explicitly before publishing (subject to dataset distribution terms). The tree describes intended project paths, not a verified inventory of the remote repository.

## 4. Setup (Fedora Linux)

Use the Python version recorded in `results/environment.json` where possible. From a terminal:

```bash
git clone https://github.com/darktheunk/turbofan-predictive-maintenance.git
cd turbofan-predictive-maintenance
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m ipykernel install --user --name turbofan --display-name "Python (turbofan)"
mkdir -p data/raw
```

Obtain the NASA C-MAPSS FD001 dataset from the NASA prognostics data repository (see reference below). Extract `train_FD001.txt`, `test_FD001.txt` and `RUL_FD001.txt` into `data/raw/`. Respect the dataset's distribution terms.

```bash
jupyter lab
```

Select the **Python (turbofan)** kernel. Notebooks locate the project root by searching upwards for `data/raw/`.

### Run order

| Notebook | Purpose |
|---|---|
| 01 | Data understanding |
| 02 | Exploratory data analysis |
| 03 | Quality checks, RUL targets and baseline split |
| 04 | Historical and final temporal feature exports |
| 05 | Historical experiments, original six-model grouped CV and supplementary 18-configuration bake-off |
| 06 | Frozen-model evaluation and explainability |
| 07 | Saved-model inference, functional tests and prototype integration checks |

For the inference demonstration, regenerate the processed data using notebooks 03 and 04 if the generated CSVs are absent. The saved model and configuration files must be present. Then run notebook 07. There is no need to rerun notebooks 05 or 06 merely to use the model. Check the model checksums before regenerating configurations; if a regenerated configuration has a different checksum, inspect its contents rather than silently replacing the reference checksum.

Historical XGBoost training uses CUDA. To run training on a CPU, explicitly use `device="cpu"` (optionally `n_jobs=-1`); results may differ slightly. Notebook 07 uses CPU inference from the saved model without retraining.

Direct dependencies include NumPy, Pandas, SciPy, Matplotlib, Seaborn, scikit-learn, XGBoost, SHAP, JupyterLab and ipykernel. Exact versions are recorded in `requirements.txt`; `requirements-lock.txt` captures the development environment, including transitive packages. The lock snapshot is not a universal cross-platform installation guarantee.

## 5. Method

### 5.1 Data understanding and quality (notebooks 01 and 03)
- All 26 columns loaded with correct names; shapes match the expected 20,631 x 26 and 13,096 x 26.
- No missing values, duplicate rows, duplicate (unit, cycle) pairs or non-finite values, in train or test.
- Every engine's cycles run 1..N with no gaps, and rows are in time order. No data was deleted or filled in the raw data.
- Training engine lifetimes: 128 to 362 cycles, mean 206.3, right-skewed. Test observed lengths: 31 to 303. Test RUL: 7 to 145.

### 5.2 Exploratory analysis (notebook 02)
- Seven columns are constant in training and carry no information: `setting_3`, `sensor_1`, `sensor_5`, `sensor_10`, `sensor_16`, `sensor_18`, `sensor_19`.
- `setting_1`, `setting_2` and `sensor_6` show weak or inconsistent degradation behaviour in the exploratory analysis and were excluded provisionally.
- Sensors 2, 3, 4, 8, 11, 13, 15, 17 rise and sensors 7, 12, 20, 21 fall toward failure, in the same direction for all 100 engines.
- `sensor_9` and `sensor_14` respond strongly in some engines and barely in others, so their linear correlation with RUL is weak. They were kept, and dropping them later made results worse.
- Aligned by RUL, engines follow the same curve at different speeds. Sensors are flat at high RUL and only bend in roughly the last 100 to 150 cycles.
- 14 sensors kept: 2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21.

### 5.3 Feature engineering (notebook 04, extended in notebook 05)
All features are computed per engine and look only backward (current and earlier cycles), checked by recomputing on truncated engines.
- Rolling mean and rolling standard deviation (window 10).
- Trailing least-squares slope of each sensor over a window (tested at 10, 20, 30, 40, 50, 60, 80, 100, 120 and the whole history).
- `cycle`, the engine's current age.
- The few NaNs (cycle 1 only, verified) were filled with 0.

### 5.4 Evaluation protocol
- **Split by engine ID, never by row.** An 80/20 engine split (`random_state=42`, IDs saved in `preprocessing_config.json`), then 5-fold **GroupKFold** over all 100 engines for model and feature comparisons.
- Transforms such as scaling are fit on training engines only.
- Models are scored against the **true, unclipped RUL**, on rows with RUL <= 145 to match the official test label range.
- Metrics: MAE, RMSE and the NASA asymmetric score (over-predicting remaining life is penalised more than under-predicting). The NASA score is a sum, so it is only compared on the same set of rows.

## 6. Experimental results

Sections 6.1 to 6.6 report training-data validation experiments, including the original six-model comparison and the supplementary 18-configuration bake-off. Section 6.7 reports the saved official test evaluation. The test-label range informed the validation scoring threshold and cap rationale, but the official test prediction errors were not used for further tuning.

### 6.1 Baseline models (single split, unclipped, rows with RUL <= 145)

| Model | MAE | RMSE |
|---|---|---|
| Dummy (mean RUL) | 45.37 | 55.42 |
| Linear Regression | 25.00 | 30.07 |
| Random Forest | 17.14 | 24.93 |

Linear Regression produced curved errors, 208 negative predictions out of 4,070, and over-predicted life in the 25 to 125 cycle range.

### 6.2 RUL clipping (Random Forest, 5-fold grouped CV, mean MAE)

| Cap on training RUL | MAE |
|---|---|
| none | 20.32 |
| 150 | 15.24 |
| **130** | **13.99** |
| 110 | 14.42 |

A cap of 130 was chosen from these four tested values. It is justified by the flat sensors at high RUL, the test RUL never exceeding 145, and the CV result. Validation is always scored against the unclipped RUL. Capping training targets does not guarantee bounded predictions.

### 6.3 Model comparison (cap 130, 5-fold grouped CV)

| Model | MAE | RMSE |
|---|---|---|
| Linear Regression | 18.36 | 22.43 |
| Random Forest | 13.99 | 18.82 |
| XGBoost | **13.53** | **18.22** |

Features at this stage: 56 (14 raw sensors, rolling mean, rolling std and slope with window 20).

### 6.4 Feature ablations (XGBoost, CV MAE)

| Features | MAE |
|---|---|
| All 56 | 13.53 |
| Without sensors 9 and 14 | 14.21 |
| Raw sensors only | 16.48 |
| Without slope | 16.65 |
| Without std | 13.48 |
| All 56 + cycle | 12.33 |
| Raw + slope (window 20) | 13.50 |
| Raw + rolling mean | 16.67 |
| Raw + slope (window 20) + cycle | 12.41 |

Slope features made a substantial contribution; rolling mean and standard deviation provided little additional benefit in the tested configurations, and `cycle` improved validation performance.

### 6.5 Slope window search (raw sensors + slope + cycle, CV MAE)

| Window | 10 | 20 | 30 | 40 | 50 | 60 | 80 | 100 | 120 | whole history |
|---|---|---|---|---|---|---|---|---|---|---|
| MAE | 14.49 | 12.41 | 10.70 | 9.45 | 8.75 | 8.19 | **7.84** | 8.02 | 8.19 | 7.81 |

The gain levels off at about 80, which was chosen as a bounded window with performance comparable to the whole-history configuration. Combining several windows gave no further gain. Long windows help little in the first 50 cycles, and the 50 to 100 cycle range remains the weakest.

### 6.6 Frozen configuration

| Item | Choice |
|---|---|
| Features (29) | 14 raw sensors, slope (window 80), `cycle` |
| Training target | RUL capped at 130 |
| Model | XGBoost: 400 trees, learning rate 0.05, max depth 5, subsample 0.8, colsample 0.8, seed 42 |
| Grouped 5-fold CV MAE | **7.843 ± 0.598** |
| Grouped 5-fold CV RMSE | **11.075 ± 0.916** |

The final feature matrix contains 29 model inputs. `train_final_features.csv` contains 31 columns, including engine ID and RUL. The feature order and window parameters are recorded in `final_feature_config.json` and `models/model_config.json`. Slopes use at least two observations; first-cycle slopes are filled with zero. Engine ID is not a model input.

#### Original six-model comparison (29 features; Trial 1 references)

All six configurations use the same five engine-disjoint folds, 130-cycle training cap and validation range of true RUL ≤ 145. Lower values are better.

| Rank | Model | MAE (mean ± SD) | RMSE (mean ± SD) | Total NASA score | NASA per row |
|---:|---|---:|---:|---:|---:|
| 1 | **XGBoost** | **7.843 ± 0.598** | **11.075 ± 0.916** | **30270.149** | **2.080** |
| 2 | Random Forest | 8.709 ± 0.644 | 12.006 ± 1.090 | 37928.625 | 2.606 |
| 3 | SVR | 11.189 ± 0.591 | 15.125 ± 0.908 | 78982.236 | 5.427 |
| 4 | Decision Tree | 12.354 ± 0.581 | 17.315 ± 0.920 | 130134.350 | 8.942 |
| 5 | KNN | 14.105 ± 0.620 | 18.998 ± 0.808 | 159667.225 | 10.971 |
| 6 | Linear Regression | 18.288 ± 1.018 | 22.347 ± 1.304 | 160026.525 | 10.996 |

SD denotes sample standard deviation across five folds, not a confidence interval. XGBoost achieves the lowest MAE in each fold and the best aggregate metrics among these tested configurations. Hyperparameter search effort was not equal across algorithms; this is not a universal ranking of algorithms.

![Grouped CV MAE comparison](results/figures/training/model_comparison_mae.png)

Original reference results: [aggregate comparison](results/model_comparison.csv) and [individual folds](results/model_comparison_folds.csv). These historical files are preserved unchanged.

#### Supplementary hyperparameter bake-off (18 configurations)

To meet the expanded academic experimental requirement, two additional hyperparameter combinations were evaluated per algorithm after the original model was frozen. Trial 1 reuses the five saved reference fold results; Trials 2 and 3 each train five new models. This gives **18 configurations, 90 fold-level evaluations and 60 additional fits** without changing the official test evaluation.

Controlled conditions:
- Same 20,631 × 29 training feature matrix (verified against the frozen feature export), 80-cycle trailing slopes and 130-cycle training target cap.
- Same five GroupKFold partitions: 80 training engines and 20 validation engines per fold; no engine overlap.
- Unclipped validation RUL ≤ 145; 14,553 scored rows per configuration (2,902 / 2,920 / 2,909 / 2,911 / 2,911 per fold).
- StandardScaler is fitted within each training fold for KNN and SVR. XGBoost uses CUDA histogram training; the other algorithms use CPU.
- Rank by mean fold MAE, with RMSE as a secondary sorting key. SD is the sample standard deviation across folds; NASA per row is the total NASA score divided by 14,553.

**Parameter configurations**

| Algorithm | Trial 1 (reference) | Trial 2 | Trial 3 |
|---|---|---|---|
| Linear Regression | intercept=True; positive=False | intercept=False; positive=False | intercept=True; positive=True |
| KNN | k=5; uniform; Euclidean | k=10; distance; Euclidean | k=15; distance; Manhattan |
| Decision Tree | depth=None; split=2; leaf=1 | depth=10; split=5; leaf=2 | depth=20; split=10; leaf=4 |
| SVR | C=10; epsilon=0.1 | C=50; epsilon=0.5 | C=100; epsilon=1.0 |
| Random Forest | 300 trees; depth=None; leaf=1 | 200 trees; depth=15; leaf=2 | 500 trees; depth=25; leaf=3 |
| XGBoost | 400 trees; depth=5; LR=0.05 | 300 trees; depth=3; LR=0.10 | 600 trees; depth=7; LR=0.03 |

Shared settings: SVR uses RBF and `gamma="scale"`; Decision Tree uses `criterion="squared_error"`; Random Forest uses `min_samples_split=2`, `max_features=1.0`, `n_jobs=-1`; tree-based models use seed 42. All XGBoost trials use `subsample=0.8`, `colsample_bytree=0.8`, `objective="reg:squarederror"`, `tree_method="hist"` and `device="cuda"`. KNN Trial 1 uses default Minkowski distance with p=2 (Euclidean); Trials 2 and 3 use `n_jobs=-1`.

**All trial results**

| Algorithm | Trial | MAE (mean ± SD) | RMSE (mean ± SD) | Total NASA score | NASA per row |
|---|---:|---:|---:|---:|---:|
| XGBoost | **1** | **7.843 ± 0.598** | **11.075 ± 0.916** | **30270.149** | **2.080** |
| XGBoost | 2 | 8.183 ± 0.740 | 11.272 ± 1.010 | 31046.875 | 2.133 |
| XGBoost | 3 | 7.906 ± 0.663 | 11.185 ± 1.026 | 31537.405 | 2.167 |
| Random Forest | **1** | **8.709 ± 0.644** | **12.006 ± 1.090** | **37928.625** | **2.606** |
| Random Forest | 2 | 8.722 ± 0.648 | 12.038 ± 1.103 | 38486.435 | 2.645 |
| Random Forest | 3 | 8.721 ± 0.649 | 12.024 ± 1.099 | 38301.078 | 2.632 |
| SVR | 1 | 11.189 ± 0.591 | 15.125 ± 0.908 | 78982.236 | 5.427 |
| SVR | 2 | 10.067 ± 0.475 | 13.686 ± 0.641 | 49888.819 | 3.428 |
| SVR | **3** | **9.751 ± 0.520** | **13.251 ± 0.629** | **45191.381** | **3.105** |
| KNN | 1 | 14.105 ± 0.620 | 18.998 ± 0.808 | 159667.225 | 10.971 |
| KNN | 2 | 13.753 ± 0.662 | 18.350 ± 0.871 | 126124.258 | 8.667 |
| KNN | **3** | **11.086 ± 0.421** | **14.869 ± 0.657** | **60425.156** | **4.152** |
| Decision Tree | 1 | 12.354 ± 0.581 | 17.315 ± 0.920 | 130134.350 | 8.942 |
| Decision Tree | 2 | 12.001 ± 0.518 | 16.647 ± 0.782 | 106621.647 | 7.326 |
| Decision Tree | **3** | **11.974 ± 0.565** | **16.647 ± 1.012** | **99273.990** | **6.822** |
| Linear Regression | **1** | **18.288 ± 1.018** | **22.347 ± 1.304** | **160026.525** | **10.996** |
| Linear Regression | 2 | 18.443 ± 1.040 | 22.568 ± 1.327 | 167519.705 | 11.511 |
| Linear Regression | 3 | 21.529 ± 0.924 | 26.402 ± 1.161 | 362202.568 | 24.889 |

Bold rows indicate the lowest mean MAE for that algorithm. Values are from the completed experiment summaries, rounded to three decimals.

**Final leaderboard — best tested configuration per algorithm**

| Rank | Model | Trial | Mean MAE | Mean RMSE | NASA per row | MAE reduction vs Trial 1 |
|---:|---|---:|---:|---:|---:|---:|
| 1 | XGBoost | 1 | 7.843 | 11.075 | 2.080 | 0.00% |
| 2 | Random Forest | 1 | 8.709 | 12.006 | 2.606 | 0.00% |
| 3 | SVR | 3 | 9.751 | 13.251 | 3.105 | 12.85% |
| 4 | KNN | 3 | 11.086 | 14.869 | 4.152 | 21.40% |
| 5 | Decision Tree | 3 | 11.974 | 16.647 | 6.822 | 3.08% |
| 6 | Linear Regression | 1 | 18.288 | 22.347 | 10.996 | 0.00% |

Improvement percentages are approximate because they use rounded reported MAE values. KNN, SVR and Decision Tree improve over their original configurations. Random Forest and Linear Regression retain Trial 1. XGBoost Trial 1 still has the lowest aggregate MAE, RMSE and NASA score per row across all 18 configurations; its advantage over XGBoost Trial 3 is small and does not establish statistical superiority. Several parameters were changed simultaneously, so the trials cannot isolate individual parameter effects. Equal numbers of supplementary trials do not imply equal historical tuning effort.

The original XGBoost model and official test predictions remain unchanged. No supplementary candidate was selected using official test prediction errors.

**Generated bake-off artifacts (notebook 05)**

| Path relative to repository root | Content |
|---|---|
| `results/bakeoff/all_configurations_folds.csv` | 90 fold-level records |
| `results/bakeoff/all_configurations_summary.csv` | 18 trial summaries and overall ranks |
| `results/bakeoff/best_model_leaderboard.csv` | Six best tested configurations |
| `results/bakeoff/hyperparameter_improvement.csv` | Original vs best MAE |
| `results/figures/bakeoff/all_18_configurations.png` | Grouped trial comparison |
| `results/figures/bakeoff/original_vs_best.png` | Original vs best configuration chart |
| `results/figures/bakeoff/final_bakeoff_leaderboard.png` | Best-model MAE with fold SD |

Run the consolidation and plot cells to generate these files before publishing them. The supplementary results are stored separately from the original comparison and frozen model files.

### 6.7 Official test evaluation (frozen configuration, run once)

The frozen model was trained on all 100 training engines. Only the **last observed cycle of each of the 100 test engines** is scored against `RUL_FD001.txt`.

| Metric | Test (100 engines) |
|---|---|
| MAE | **9.12** |
| RMSE | **11.94** |
| NASA score | **220.4** |
| Mean signed error (+ = over-predicts life) | -0.1 |

![Actual versus predicted RUL](results/figures/evaluation/actual_vs_predicted.png)

The test MAE is about 1.3 cycles above the CV figure of 7.84. The two are not directly comparable: the test score uses 100 single cutoffs and is noisier, while CV scores every row with RUL <= 145. Many settings were also chosen on the training engines.

Error by how long the test engine was observed:

| Observed cycles | Engines | Mean signed error | MAE |
|---|---|---|---|
| 31 to 70 | 14 | +5.1 | 12.2 |
| 71 to 130 | 31 | +2.0 | 12.2 |
| 131 to 200 | 47 | -2.1 | 6.4 |
| over 200 | 8 | -5.7 | 7.7 |

Engines with short observed histories are the weakest. The overall bias of -0.1 hides over-prediction on short histories and under-prediction on long ones. The five largest misses were engines 67, 30, 2, 50 and 45 (errors of +36.5, -32.7, +29.7, +28.8 and -28.8).

### 6.8 Explainability (SHAP, final model)

SHAP values were computed on 3,000 training rows with `TreeExplainer` (the reconstruction check matched the model to 0.00014 cycles). They show what the model relies on, not which component physically fails.

- `cycle` is the most influential feature (mean |SHAP| 10.7 cycles, about 19% of total importance). Its effect is non-monotonic: it pushes predictions up in the first 50 cycles, down around cycles 80 to 130, and fades toward zero after about 150.
- The slope features carry about 50% of total importance.
- Per-sensor totals (raw plus slope): `sensor_11` (8.1), `sensor_4` (7.4) and `sensor_12` (5.7) lead, followed by sensors 7, 15, 20, 9, 14 and 17.
- High values of `sensor_11` and `sensor_4`, and high slopes of `sensor_9` and `sensor_14`, push predicted RUL down. Sensors 9 and 14 matter through their slopes, which supports keeping them.

![SHAP beeswarm](results/figures/shap/shap_beeswarm.png)

### 6.9 Lifetime bias

Errors depend on how long an engine lives in total (observed cycles plus true RUL). On the test engines the correlation between error and total lifetime is -0.5.

| Total lifetime | Test engines | Mean signed error | MAE |
|---|---|---|---|
| up to 177 | 27 | +9.3 | 11.1 |
| 178 to 229 | 48 | -1.8 | 7.2 |
| over 229 | 25 | -6.9 | 10.6 |

Short-lived engines are over-predicted (the dangerous direction) and long-lived ones under-predicted, partly because of the RUL cap of 130. A grouped CV on training engines, with and without `cycle`, showed that `cycle` reduces this bias and the MAE in all three lifetime buckets:

| Total lifetime | Bias with / without `cycle` | MAE with / without `cycle` |
|---|---|---|
| up to 177 | +6.8 / +9.8 | 9.8 / 12.9 |
| 178 to 229 | -1.1 / +1.5 | 7.0 / 8.1 |
| over 229 | -4.0 / -9.6 | 7.6 / 11.4 |

The pull toward a typical lifetime is therefore regression toward the mean in general, which `cycle` partly corrects, and it is not caused by `cycle`. Total lifetime is only known for engines that ran to failure, so this analysis is diagnostic and not a usable feature.

## 7. Inference pipeline

Notebook 07 loads `models/xgb_final.json` and the frozen configurations. It validates the input, reconstructs causal features and predicts on CPU without retraining.

### Input schema

A CSV or DataFrame requires these 16 columns:

```csv
unit,cycle,sensor_2,sensor_3,sensor_4,sensor_7,sensor_8,sensor_9,sensor_11,sensor_12,sensor_13,sensor_14,sensor_15,sensor_17,sensor_20,sensor_21
```

Engine IDs and operating cycles must be positive integers; each engine history must start at cycle 1 and have no gaps or duplicate engine-cycle pairs. Sensor readings must be finite and numerical. Duplicate CSV headers (including extra columns) are rejected before Pandas can rename them. Extra columns are ignored; true RUL is not needed. Histories are sorted before feature construction.

### Usage

After executing the definitions and setup in notebook 07, run the following in a notebook cell:

```python
predictions = predict_from_csv(
    INFERENCE_DIR / "samples" / "single_engine_input.csv",
    mode="single",
    output_path=INFERENCE_DIR / "example_predictions.csv"
)
display(predictions)
```

| Mode | Output |
|---|---|
| `single` | Latest RUL for exactly one engine |
| `batch` | Latest RUL for each engine |
| `trajectory` | RUL at each observed cycle |

The functions `predict_single_engine`, `predict_batch` and `predict_trajectory` also accept DataFrames directly. Example inputs and an empty CSV header template are generated under `results/inference/samples/`.

![Training-engine inference demonstration](results/figures/inference/engine_1_trajectory.png)

This trajectory is an in-sample functionality demonstration, not independent test performance. Predictions are not artificially smoothed or clipped. They may fluctuate or fall outside physically meaningful bounds.

### 7.1 Interactive Streamlit prototype

**Turbofan Health Monitor** is a local web application built with Streamlit and Plotly. It reuses the frozen XGBoost model and Notebook 07 inference functions. The final interface uses a light editorial theme with crimson accents, warm beige surfaces and white plotting areas.

| Page | Function |
|---|---|
| Overview | Official test metrics, validation MAE, experimental coverage and system architecture |
| RUL Prediction | Built-in or uploaded CSV, single/batch predictions, per-engine RUL trajectory and downloadable predictions |
| Sensor Analysis | Select engines and retained sensors; visualize raw histories, trailing slope features and standardized trends |
| Model Performance | Inspect all 18 trial configurations, MAE/RMSE/NASA comparisons, official test predictions and global SHAP importance |
| Live Monitoring | Simulated historical replay with engine/sensor selection, play/pause/reset, previous/next cycle, playback speed and revealed prediction export |

```mermaid
flowchart LR
    A[CSV or built-in sample] --> B[Validate history]
    B --> C[29 causal features]
    C --> D[Saved XGBoost on CPU]
    D --> E[RUL predictions]
    E --> F[Streamlit and Plotly]
    G[Notebook 05 bake-off CSVs] --> F
    H[Notebook 06 test and SHAP exports] --> F
```

`prototype/app.py` contains navigation, chart rendering and replay controls. `prototype/inference.py` is the reusable backend, synchronized with Notebook 07's prediction methodology, including duplicate-header rejection. `prototype/verify_backend.py` compares inference with saved demonstration predictions. There is no separate `visualization.py` module: charts are implemented in `app.py`.

Historical replay precomputes the causal prediction trajectory and progressively reveals observations. Predictions at any displayed cycle use only the history up to that cycle. Playback speed (1, 2, 5, 10 or 20 cycles per second) is illustrative; this is not live aircraft telemetry. Neither the UI nor the backend retrains the model.

### 7.2 Demonstration workflow

The built-in samples are exported by Notebook 07 under `results/inference/samples/`.

| File | Purpose |
|---|---|
| `single_engine_input.csv` | Engine 1 through cycle 100; upload and basic prediction demo |
| `batch_engine_input.csv` | Five engine histories (510 observations); batch, sensor analysis and replay demo |
| `input_template.csv` | Header-only input schema; fill with valid histories before predicting |

Expected batch output from the saved Notebook 07 demonstrations (rounded):

| Engine | Observed cycles | Predicted RUL (cycles) |
|---:|---:|---:|
| 1 | 100 | 89.270 |
| 2 | 80 | 127.716 |
| 3 | 120 | 63.691 |
| 4 | 60 | 128.770 |
| 5 | 150 | 125.838 |

For a presentation, open Overview, upload the single-engine CSV in RUL Prediction, switch to the built-in batch sample, inspect sensor 11 and its trailing slope, show the 18-trial Model Performance page, then replay Engine 5 in Live Monitoring. Download the latest predictions or complete trajectories if needed. These are training-engine functionality demonstrations, not official test results.

### 7.3 Prototype artifacts and troubleshooting

The app reads existing artifacts rather than training models or embedding fabricated charts. Confirm these files are present before sharing the repository:

| Required path (relative to root) | Used by |
|---|---|
| `models/xgb_final.json` | Frozen CPU inference |
| `models/model_config.json` | Model feature order and configuration |
| `data/processed/final_feature_config.json` | Sensor selection and slope definition |
| `results/inference/samples/single_engine_input.csv` | Single demo |
| `results/inference/samples/batch_engine_input.csv` | Batch demo and replay |
| `results/inference/single_engine_predictions.csv` | Backend parity check |
| `results/inference/batch_engine_predictions.csv` | Backend parity check |
| `results/inference/engine_trajectory_predictions.csv` | Backend parity check |
| `results/bakeoff/all_configurations_summary.csv` | 18-trial performance |
| `results/bakeoff/best_model_leaderboard.csv` | Overview validation benchmark |
| `results/test_metrics_final.json` | Official test metrics |
| `results/test_predictions_final.csv` | Official test graphs |
| `results/shap_feature_importance.csv` | Global SHAP visualization |

- Missing dependencies: activate the intended environment, install `prototype/requirements.txt`, and run `python -m pip check`. The prototype dependencies include Streamlit, Plotly, NumPy, Pandas, SciPy, scikit-learn and XGBoost. No Graphviz installation is needed.
- Missing artifacts: inspect the app's sidebar **System diagnostics** and restore the existing frozen files. Notebook 05's final consolidation cells can regenerate bake-off summaries from saved fold results. Notebook 07 can regenerate demonstration exports if its inputs are available. Do not rerun Notebook 06 merely to launch the app; it contains model training and official test export cells.
- Invalid uploads: use the 16-column schema above and contiguous histories from cycle 1. Check duplicate headers, missing sensor columns, gaps and non-finite values.
- Incorrect theme: launch from `prototype/` and restart Streamlit after changes to `.streamlit/config.toml`.
- If port 8501 is occupied, add `--server.port 8502` to the launch command.

## 8. Limitations and caveats

- Many variants were compared on the same 100 engines, so CV performance may be optimistic. The official test predictions were generated for the frozen configuration; the test-label range was known during experimental design. Its result is a single run on 100 engines and is therefore noisy.
- Engines with short observed histories and engines with unusually short or long total lifetimes are predicted less accurately (section 6.7 and 6.9). Short-lived engines are over-predicted on average, which is the dangerous direction for maintenance.
- It is not yet understood why long slope windows help so much. This is reported as an empirical result.
- `cycle` is the most influential feature and acts as an age prior. It improved CV in all five folds and reduced lifetime bias, and it is available at prediction time, but it is not a physical signal.
- The RUL ≤ 145 validation threshold and part of the cap rationale use knowledge of the test-label range; complete test isolation cannot be claimed.
- `sensor_6` and the operating settings were not ablated. The three trials per algorithm are a limited joint-parameter comparison, not an exhaustive search. Repeated selection on the same folds can inflate the apparent improvements; nested CV or new independent evaluation would be needed to estimate selection-adjusted performance. Deep learning is outside the current traditional-ML project scope.
- FD001 has a single operating condition and fault mode, so results do not transfer to FD002 to FD004 without further work.

- Numerical input checks do not establish physical sensor compatibility. Prediction uncertainty is not quantified. Inference is an academic demonstration, not operational maintenance guidance.

## 9. Future work

- Investigate short-history prediction and lifetime bias using training-only validation and new independent evaluation data.
- Study uncertainty estimation and conservative maintenance decision support.
- Evaluate generalization across FD002–FD004 with appropriate operating-condition handling.
- Extend the existing Streamlit prototype with an optional hosted deployment or API, subject to appropriate validation. Explore actual streaming integration only when compatible data and safety requirements are available.

## 10. Team

| Member | Role | Responsibility |
|---|---|---|
| Raman | Data Science | Dataset analysis, preprocessing, feature engineering, model development |
| Jasleen | Backend | Model integration, inference pipeline, API if required |
| Lipisha | Visualization | Results visualization, dashboard or interface, documentation and presentation |

Manav Rachna University, Faridabad — B.Tech CSE (AI & ML), Semester 3. Presentation responsibilities are divided across data analysis and preprocessing, feature engineering and model development, and evaluation and inference. Individual contribution claims should be confirmed by the team. All members should understand the problem, dataset, RUL prediction and final model.

## 11. Reproducibility

- Raw data is never modified. Derived data goes to `data/processed/`, outputs to `results/`.
- The engine split, kept columns and chosen settings are recorded in `data/processed/preprocessing_config.json`.
- The original comparison and supplementary 18-configuration bake-off use the same engine-grouped folds and fixed seeds where applicable; earlier baseline experiments use the recorded 80/20 split.
- Trial 1 fold results are recovered from `results/model_comparison_folds.csv`; the new trials are recorded separately in `results/bakeoff/`. The consolidation cells check unique model/trial/fold combinations, 5 folds per trial, 90 total records, matching evaluation row counts and finite metrics.
- The supplementary bake-off verifies the reconstructed feature matrix against the frozen feature export. It does not retrain or overwrite `models/xgb_final.json` or rerun official test scoring.
- Experiment tables are saved in `results/`.

### Integrity and verification

```bash
sha256sum -c models/SHA256SUMS
python -m pip check
```

The checksum manifest establishes an integrity baseline for the saved model and frozen configurations.

The project workflow reported successful execution of notebook 07 in a separate virtual environment on the same development machine, with prediction consistency checked against baseline exports. See `results/reproducibility_report.json` for measured numerical differences and test results.

Notebook 06 includes an additional supplementary bake-off artifact verification section. The inference notebook includes 25 feature consistency checks, multi-engine isolation checks, single/batch and trajectory consistency checks, CSV round-trip checks, 15 invalid-input tests and three valid edge-case tests. The invalid-input test report is saved in `results/inference/validation_test_report.csv`.

Notebook 07 Section 14 adds prototype integration regression checks (single/batch/trajectory parity, historical replay causality, and rejection of duplicate sensor and extra-column CSV headers). Local execution reported `Prototype backend integration checks: PASSED` without model training, official test re-evaluation or persistent file writes. To rerun the prototype-specific parity test from the project root:

```bash
python prototype/verify_backend.py
```

The app and the updated backend are separate from the research notebooks. Browser smoke tests should cover each of the five pages, sample and uploaded CSVs, invalid input rejection, replay controls and downloads. The redesigned theme does not change the model. No new independent official test results are implied by prototype checks.

To reproduce the inference execution in a fresh environment after preparing the data and model artifacts, register the environment's kernel and execute notebook 07:

```bash
python -m ipykernel install --user --name turbofan-repro
OUT_DIR=$(mktemp -d)
jupyter nbconvert --to notebook --execute notebooks/07_inference_pipeline.ipynb \
  --ExecutePreprocessor.kernel_name=turbofan-repro \
  --ExecutePreprocessor.timeout=600 --output-dir "$OUT_DIR"
```

This writes a separate executed notebook, but the notebook also regenerates inference CSVs and figures inside the repository. Back up those outputs before running if you intend to compare them against a baseline. Independent inference execution does not establish full training reproducibility or compatibility across operating systems.

### Publishing checklist

Before pushing to GitHub, inspect `git status` and `git diff --cached --stat`. Confirm the app, backend, verification script, requirements, theme, model/configuration files, small demonstration CSVs and performance exports are tracked. Use `git check-ignore -v <path>` to diagnose excluded artifacts; only force-add specific files that are intentionally publishable. Do not commit virtual environments, caches, backup source files, credentials or bulk raw datasets. If adding real prototype screenshots, save them under `results/figures/prototype/` and link only files that exist. A generated poster or mockup is not a screenshot of the running app.

## 12. Reference

A. Saxena and K. Goebel, *Turbofan Engine Degradation Simulation Data Set*, NASA Ames Prognostics Data Repository, 2008 (C-MAPSS, FD001).

Dataset attribution is retained from the original project documentation. The project uses simulated sensor histories, not measurements from operational aircraft.
