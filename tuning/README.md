# Historical hyperparameter tuning

Use the [Validation Studio](../docs/validation-studio.md) for the revised manuscript. It tunes XGBoost and Random Forest on inner grouped validation folds within each outer training partition.

`tune.py` is the historical Optuna entry point. Every trial evaluates its candidate on `train.test_data_path` and returns that accuracy as the optimization objective. This file is therefore a **selection/validation dataset**, even though the variables call it a test set. Its optimized score is not performance on an untouched final test set.

Historical reproduction requires `CZU_ALLOW_LEGACY_RANDOM_SPLIT=1`:

```bash
export CZU_ALLOW_LEGACY_RANDOM_SPLIT=1
python tuning/tune.py
```

On Windows PowerShell, set `$env:CZU_ALLOW_LEGACY_RANDOM_SPLIT = '1'` for that session. A custom configuration can be the first argument. Do not reuse historical tuned scores as revised independent validation results or expect automatic identity isolation on a newly combined animal dataset.
