# Cross-validation scripts

This folder contains the cross-validation workflow.

## Scripts

- `cv_preprocess.py`: Generate the shared feature dataset for CV.
- `cv_train.py`: Train CV folds and collect per-fold metrics.
- `cv_evaluation.py`: Run advanced CV evaluation on a completed CV run.

## Usage

Run scripts from the repository root:

```bash
python cv_scripts/cv_preprocess.py
python cv_scripts/cv_train.py
python cv_scripts/cv_evaluation.py --run-dir experiments_cv/<cv_run_folder>
```

The CV scripts default to `configs/cv_config.yaml` unless you provide an
alternate path.
