# Predictive Maintenance of Turbofan Engines Through Multivariate Sensor Data Analysis

Predicting the **Remaining Useful Life (RUL)** of turbofan engines from multivariate sensor time series, using the NASA C-MAPSS **FD001** subset.

**Status:** Machine learning implementation, official test evaluation, SHAP explainability, reusable inference and independent-environment inference verification are complete (as reported in the project development workflow). Academic report and presentation are separate deliverables.

| Final model | Grouped CV MAE | Official test MAE | Official test RMSE | Official NASA score |
|---|---:|---:|---:|---:|
| XGBoost (29 features) | 7.843 | 9.12 | 11.94 | 220.4 |

MAE and RMSE are measured in operating cycles. The official test predictions were generated for the frozen model; the test-label range was known during validation protocol design, so complete test isolation is not claimed.

**Scope:** Traditional supervised machine learning regression; academic demonstration, not a certified aircraft maintenance system.

## Contents

- [Problem](#1-problem)
- [Dataset](#2-dataset)
- [Repository structure](#3-repository-structure)
- [Setup](#4-setup-fedora-linux)
- [Method](#5-method)
- [Experimental results](#6-experimental-results)
- [Inference pipeline](#7-inference-pipeline)
- [Limitations](#8-limitations-and-caveats)
- [Future work](#9-future-work)
- [Team](#10-team)
- [Reproducibility](#11-reproducibility)
- [Reference](#12-reference)

---

## 1. Problem

RUL is the number of operating cycles an engine has left before it fails. Predicting it lets maintenance be planned before a failure, which reduces unexpected downtime and cost.

Given the sensor readings of an engine up to some cycle, predict how many cycles remain.

Objectives are to investigate sensor degradation, construct causal temporal features, compare traditional regression models on engine-disjoint folds, evaluate a frozen model, explain its predictions and provide a reusable inference interface.

```mermaid
flowchart TD
    A[FD001 sensor histories] --> B[Quality checks and sensor selection]
    B --> C[Trailing temporal features]
    C --> D[Engine-grouped cross-validation]
    D --> E[Frozen XGBoost model]
    E --> F[Official test evaluation]
    E --> G[SHAP and diagnostic analysis]
    E --> H[CPU inference from CSV or DataFrame]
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
├── results/
│   ├── figures/
│   ├── inference/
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

Historical experiment tables are also retained in `results/`. Bulk raw and generated CSV datasets are excluded from new Git tracking under the project's intended tracking policy.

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
| 05 | Historical experiments and six-model grouped CV |
| 06 | Frozen-model evaluation and explainability |
| 07 | Saved-model inference and functional tests |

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

Sections 6.1 to 6.6 report training-data validation experiments, including the final six-model comparison. Section 6.7 reports the saved official test evaluation. The test-label range informed the validation scoring threshold and cap rationale, but the official test prediction errors were not used for further tuning.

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

#### Final six-model comparison (29 features)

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

Full results: [aggregate comparison](results/model_comparison.csv) and [individual folds](results/model_comparison_folds.csv).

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

Engine IDs and operating cycles must be positive integers; each engine history must start at cycle 1 and have no gaps or duplicate engine-cycle pairs. Sensor readings must be finite and numerical. Extra columns are ignored; true RUL is not needed. Histories are sorted before feature construction.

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

## 8. Limitations and caveats

- Many variants were compared on the same 100 engines, so CV performance may be optimistic. The official test predictions were generated for the frozen configuration; the test-label range was known during experimental design. Its result is a single run on 100 engines and is therefore noisy.
- Engines with short observed histories and engines with unusually short or long total lifetimes are predicted less accurately (section 6.7 and 6.9). Short-lived engines are over-predicted on average, which is the dangerous direction for maintenance.
- It is not yet understood why long slope windows help so much. This is reported as an empirical result.
- `cycle` is the most influential feature and acts as an age prior. It improved CV in all five folds and reduced lifetime bias, and it is available at prediction time, but it is not a physical signal.
- The RUL ≤ 145 validation threshold and part of the cap rationale use knowledge of the test-label range; complete test isolation cannot be claimed.
- `sensor_6` and the operating settings were not ablated. The comparison does not establish globally optimal hyperparameters. Deep learning is outside the current traditional-ML project scope.
- FD001 has a single operating condition and fault mode, so results do not transfer to FD002 to FD004 without further work.

- Numerical input checks do not establish physical sensor compatibility. Prediction uncertainty is not quantified. Inference is an academic demonstration, not operational maintenance guidance.

## 9. Future work

- Investigate short-history prediction and lifetime bias using training-only validation and new independent evaluation data.
- Study uncertainty estimation and conservative maintenance decision support.
- Evaluate generalization across FD002–FD004 with appropriate operating-condition handling.
- Extract the inference functions into a reusable module or develop an optional dashboard/API.

## 10. Team

| Member | Role | Responsibility |
|---|---|---|
| Raman | Team Lead & ML Engineer | Project architecture, feature engineering, model development, cross-validation and technical leadership |
| Jasleen | Software & ML Engineer | Model integration, inference pipeline, robustness testing and reproducibility |
| Lipisha | Data Analyst & Research Associate | Data preprocessing, EDA, visualization, explainability and research documentation |


## 11. Reproducibility

- Raw data is never modified. Derived data goes to `data/processed/`, outputs to `results/`.
- The engine split, kept columns and chosen settings are recorded in `data/processed/preprocessing_config.json`.
- The final six-model comparison uses the same engine-grouped folds and fixed seeds where applicable; earlier baseline experiments use the recorded 80/20 split.
- Experiment tables are saved in `results/`.

### Integrity and verification

```bash
sha256sum -c models/SHA256SUMS
python -m pip check
```

The checksum manifest establishes an integrity baseline for the saved model and frozen configurations.

The project workflow reported successful execution of notebook 07 in a separate virtual environment on the same development machine, with prediction consistency checked against baseline exports. See `results/reproducibility_report.json` for measured numerical differences and test results.

The inference notebook includes 25 feature consistency checks, multi-engine isolation checks, single/batch and trajectory consistency checks, CSV round-trip checks, 15 invalid-input tests and three valid edge-case tests. The invalid-input test report is saved in `results/inference/validation_test_report.csv`.

To reproduce the inference execution in a fresh environment after preparing the data and model artifacts, register the environment's kernel and execute notebook 07:

```bash
python -m ipykernel install --user --name turbofan-repro
OUT_DIR=$(mktemp -d)
jupyter nbconvert --to notebook --execute notebooks/07_inference_pipeline.ipynb \
  --ExecutePreprocessor.kernel_name=turbofan-repro \
  --ExecutePreprocessor.timeout=600 --output-dir "$OUT_DIR"
```

This writes a separate executed notebook, but the notebook also regenerates inference CSVs and figures inside the repository. Back up those outputs before running if you intend to compare them against a baseline. Independent inference execution does not establish full training reproducibility or compatibility across operating systems.

## 12. Reference

A. Saxena and K. Goebel, *Turbofan Engine Degradation Simulation Data Set*, NASA Ames Prognostics Data Repository, 2008 (C-MAPSS, FD001).

Dataset attribution is retained from the original project documentation. The project uses simulated sensor histories, not measurements from operational aircraft.
