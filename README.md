
# Red Deer Behavior Classification with XGBoost  
_A structured machine learning pipeline for animal behavioral classification using accelerometer and magnetometer data._

---

## 📖 Overview

-This repository provides a comprehensive pipeline to classify animal behaviors from accelerometer and magnetometer sensor data. The pipeline includes:

- **Data preprocessing:** smoothing, downsampling, and train/test splitting.
- **XGBoost model training:** balancing classes, correct evaluation.
- **Inference workflow:** generating ethograms compatible with radio-collar analysis software.
- **Organized experiment logging:** reproducible results, detailed console logs, metrics, and visualizations.

---

## 📚 Citation (in preparation, 2026)
Please cite the following publication when using this repository:

Machine-Learning Classification of Red Deer Behaviour Using Multisensor Biologging: An XGBoost Approach  
2026 (in preparation)  
Anna Pilská (1)\*, Miloš Ježek (1), Václav Silovský (1), Mark Holton (3), Rory Wilson (3),
Luděk Bartoš (1,4), Adrian F. Meyer (2)  
1 Department of Game Management and Wildlife Biology, Faculty of Forestry and Wood Sciences, Czech University of Life Sciences, Czech Republic  
2 Institute Geomatics, University of Applied Sciences and Arts Northwestern Switzerland (FHNW), Muttenz, Switzerland  
3 Swansea Lab for Animal Movement, Biosciences, College of Science, Swansea University, Swansea, UK  
4 Department of Ethology, Institute of Animal Science, Prague, Czechia

---

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone <repo_url>
cd animal-behavior-classification
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. (Optional) Run the example notebook
The notebook `run_example_inference.ipynb` installs dependencies, unpacks the
example dataset from `example_data/`, and runs inference with the bundled
example model.

### 4. Configure `configs/config.yaml`

Update paths and parameters in `configs/config.yaml` to match your local environment:
```yaml
preprocess:
  raw_data_path: "./data/export_training_172.csv"
  train_output_path: "./processed_data/train.csv"
  test_output_path: "./processed_data/test.csv"
  # Fraction of data reserved for testing
  test_size: 0.15
  smoothing_window: 5
  smoothing_polyorder: 2
  feature_duration: 1

train:
  train_data_path: "./processed_data/train.csv"
  test_data_path: "./processed_data/test.csv"
  min_duration_path: "./data/min_duration_behav.csv"
  apply_min_duration: false
  experiment_base_dir: "./experiments"
  smoothing_window: 5
  smoothing_polyorder: 2
  feature_duration: 1
  feature_window: 4
  oversampling:
    enabled: true
    mode: strict  # 'strict' or 'moderate'
    moderate_ratio: 0.5
  xgboost_params:
    n_estimators: 200
    learning_rate: 0.1
    max_depth: 7
    subsample: 0.8
    colsample_bytree: 0.8
    random_state: 42
    n_jobs: -1

inference:
  weights_path: "<update_after_training>"
  input_file: "./processed_data/test.csv"
  output_file: "<experiment_folder>/predicted_ethogram.csv"
  smoothing_window: 5
  smoothing_polyorder: 2
  feature_duration: 1
  feature_window: 4
  min_duration_path: "./data/min_duration_behav.csv"
  apply_min_duration: false
  steps:
    smoothing: true               # turn off to skip Savitzky-Golay smoothing
    plausibility_checks: true     # skip to bypass resting/sleeping plausibility rules
    min_duration: false           # enable to enforce minimum bout durations
  exports:
    ethogram_csv: true            # disable to skip CSV ethogram creation
    plots: false                  # master toggle for plot generation
    ethogram_matrix: false         # disable to skip ethogram matrix PDF
    hourly_comparison: false       # disable to skip hourly comparison PDF generation
    metrics: false                # disable to skip evaluation CSV/plots
    metrics_plots: false           # disable to skip plotting confusion/ROC/PR curves
    full_predictions: false       # enable to emit per-row predictions (_full.csv)
    chunked_ethograms: false      # enable to split ethograms by day

tune:
  n_trials: 20
  direction: maximize
  port: 8080
  search_space:
    n_estimators: {min: 200, max: 2000}
    learning_rate: {min: 0.01, max: 0.3}
    max_depth: {min: 3, max: 10}
    subsample: {min: 0.5, max: 1.0}
    colsample_bytree: {min: 0.5, max: 1.0}
    gamma: {min: 0.0, max: 5.0}
    min_child_weight: {min: 1, max: 10}
    reg_alpha: {min: 0.0, max: 1.0}
    reg_lambda: {min: 0.0, max: 5.0}
```

---

## ⚙️ Workflow

### Step 1: Preprocess Data
Applies smoothing and downsampling before splitting the data into stratified train/test CSV files. Verbose statistics describe each step.

```bash
python pipeline_scripts/preprocess.py
```

This generates:
- `./processed_data/train.csv`
- `./processed_data/test.csv`

---

### Step 2: Train Model
Loads the fully preprocessed data, extracts statistical features, balances classes, and trains an XGBoost classifier.
Oversampling of minority classes can be toggled or relaxed via the
`train.oversampling` section in `configs/config.yaml`.
The configuration file used for the run is copied to the experiment folder for reproducibility.

```bash
python pipeline_scripts/train.py
```

Outputs organized in:
```
experiments/experiment_<timestamp>/
├── config.yaml
├── logs/training_log.txt
├── models/xgb_model.json
├── models/classes.npy
├── models/feature_names.npy
├── metrics/
│   ├── summary.csv
│   ├── confusion_matrix.csv
│   └── classification_report.csv
└── plots/
    ├── confusion_matrix.png
    ├── confusion_matrix_normalized.png
    ├── classification_report.png
    ├── roc_curves.png
    ├── precision_recall_curves.png
    └── feature_importance.png
```

After training, **update `weights_path`** in `configs/config.yaml`.
The corresponding `classes.npy` and `feature_names.npy` files in the same
folder are used automatically during inference.

### Step 2b: Hyperparameter Tuning
Run an Optuna search over XGBoost parameters. The study database and dashboard
are stored in a new experiment folder.

```bash
python tuning/tune.py
```

---

### Step 2c: Cross-Validation Workflow (CV Mode)
The cross-validation pipeline uses three scripts so you can reuse extracted
features across folds and keep metrics organized.

1) **Pre-extract CV features** (single shared dataset):
```bash
python cv_scripts/cv_preprocess.py
```
This reads ``configs/cv_config.yaml`` → ``cv_preprocess`` and writes a consolidated
features CSV (``features_output_path``). The features file is reused in every fold.

2) **Train CV folds**:
```bash
python cv_scripts/cv_train.py
```
Key outputs include:
- ``experiments_cv/cv_run_<timestamp>/`` (config copy + top-level metrics/logs/plots)
- ``fold_XX/`` directories with ``models/``, ``metrics/``, ``plots/``, ``logs/``, and
  ``predictions/`` (train/test/combined ethogram CSVs per fold)
- Threshold analysis for confidence-based inference recommendations

3) **Evaluate CV runs** with the advanced diagnostics suite:
```bash
python cv_scripts/cv_evaluation.py --run-dir <cv_run_folder>
```
Outputs are written to ``<cv_run_folder>/cv_evaluation/`` with ``metrics/`` and ``plots/``
subfolders for tables and figures (permutation importance, learning curves, calibration,
decision curves, McNemar tests, SHAP summaries, and more).

---

### Step 3: Run Inference
Generates ethogram predictions at 10 Hz, ensuring compatibility with analysis software.
Behaviors in the exported ethogram are written as numeric codes (1–14) rather
than textual labels so the radio-collar software can correctly interpret them.
If the "Other" category is removed via configuration, the exporter inserts an
"NA" placeholder with code `7` in the header so tools such as DDMT keep the
expected sequence of behaviour IDs.
Rows in the final CSV are sorted chronologically so behaviors play back in order.
Both feature extraction and PDF generation now show progress bars. PDF creation
uses multiple CPU cores for faster processing and outputs a multi-page
comparison of ground truth categories with the new predictions.

Use the `inference.steps` and `inference.exports` toggles to enable or skip
expensive stages (e.g., smoothing, per-row exports, plots, and metrics) when
you only need quick predictions. Feature extraction iterates over grouped
timestamps without materialising every slice in memory, which makes inference
friendlier for very large CSVs.

```bash
python pipeline_scripts/inference.py
```

Results stored at:
```
<experiment_folder>/predicted_ethogram.csv
<experiment_folder>/hourly_comparison.pdf
```

---

## 📁 Project Structure

```
project/
├── configs/                # Configuration files
├── data/                   # Raw data files
├── processed_data/         # Train/test CSV files
├── experiments/            # Logs, models, results
├── experiments_cv/         # Cross-validation runs
├── example_data/           # Example ZIP datasets
├── example_model/          # Example trained model + outputs
├── helpers/                # Utility scripts
├── pipeline_scripts/       # Preprocess/train/inference entry points
├── cv_scripts/             # Cross-validation scripts
├── tuning/                 # Hyperparameter tuning (Optuna)
├── run_example_inference.ipynb  # End-to-end example notebook
├── requirements.txt        # Dependencies
└── README.md               # Project documentation
```

---

## 📊 Methodology Details

### Data Preprocessing
- **Smoothing:** Savitzky-Golay filter (`scipy`).
- **Downsampling:** Aggregation to 1Hz (median).
- **Feature Extraction:** Statistical features over defined windows.

### Model Training
- **Split data** first, then balance training set (preventing leakage).
- **XGBoost** multiclass classifier with tuned hyperparameters.
- Evaluation on strictly reserved test set (accuracy with 95% CI, AUC, Cohen's kappa, approximate AIC, and a suite of visual reports).
  Confusion matrices (raw and normalised), per-class ROC and precision-recall curves, feature importance, and a bar-chart view of the classification report are automatically saved in each experiment folder.

### Ethogram Generation
- **Min-duration enforcement:** avoids unrealistic short behavior predictions.
- **Upsampling to 10Hz:** repeats classification results to match required software format.

---

## 📌 Reproducibility
- **Detailed logging:** Comprehensive console logs for reproducibility.
- **Visualization and Metrics:** All results clearly saved and documented.
- **Structure suitable for publication** in behavioral ecology and remote sensing contexts.

✅ **Ready-to-use pipeline for scientifically rigorous animal behavior classification.**

---

## 🗂️ Version History

- **v1.4.0 – January 8, 2026**
  - Added comprehensive Cross-Validation (CV) reporting with detailed summary tables and advanced statistical analyses.
  - Included Random Forest baseline model alongside XGBoost for improved benchmarking.
  - Implemented dataset loading progress logging and timed logging for CV evaluation steps.
  - Optimized permutation importance calculations, significantly improving evaluation baseline stability.
  - Enhanced baseline evaluation robustness by resolving NaN input errors in learning curves and logistic regression convergence issues.
- **v1.3.0 – November 23, 2025**
  - Improved inference pipeline with advanced export toggles and handling for large file exports.
  - Adjusted inference output formats to streamline processing.
  - Added boolean toggles to inference pipeline to enable selective exporting.
- **v1.2.0 – September 11, 2025**
  - Added full inference prediction outputs with comprehensive export capabilities.
  - Enhanced confidence threshold analysis, filtering predictions based on scores.
  - Improved ethogram compatibility and robustness by fixing inconsistencies in ROC metrics and confusion matrices.
- **v1.1.0 – August 14, 2025**
  - Introduced chunked inference for efficient processing and included plausibility checks.
  - Provided an option to replace or exclude the "Other" behavioral category during model training and inference.
  - Parallelized ethogram PDF generation and improved data export accuracy by ensuring time-ordered outputs and aggregated behavior durations.
- **v1.0.0 – September 2025 (Initial Major Release)**
  - Integrated behavior predictions fully compatible with DDMT software.
  - Added detailed evaluation metrics (Accuracy, AUC, Cohen's Kappa, MCC) and extensive model diagnostics (ROC, Precision-Recall curves, confusion matrices).
  - Implemented parallel preprocessing and feature extraction pipelines, significantly accelerating workflow.
  - Established robust inference processes including ground-truth visualization in ethogram PDFs and optimized XGBoost defaults.
- **v0.3.0 – August 14, 2025**
  - Implemented chunked inference processing with built-in plausibility checks.
  - Added option to selectively exclude "Other" behavior category from predictions.
  - Parallelized ethogram PDF generation for increased efficiency.
- **v0.2.0 – August 6, 2025**
  - Enhanced ethogram visualization and ensured exported CSVs are ordered chronologically.
  - Aggregated consecutive behavior durations for more accurate ethogram reporting.
  - Added success and completion messages post script execution.
- **v0.1.0 – July 16, 2025**
  - Improved feature extraction performance through parallel preprocessing.
  - Enhanced PDF generation efficiency using parallel processing methods.
  - Added ethogram matrix PDF exports with configurable minimum-duration parameters.
  - Made feature window duration adjustable via configuration files.
