# Historical cross-validation scripts

Use the [Validation Studio](../docs/validation-studio.md) for the revised manuscript. It separates animals and recording blocks, tunes inside outer training partitions and records explicit splits.

These scripts are retained for understanding and reproducing the historical analysis. Their default workflow uses repeated random feature-window splits, rather than animal holdout. Preprocessing occurs before splitting. Adding an `animal_id` column does not make this path animal-aware: the historical feature extractor groups by timestamp alone.

| Script | Historical function |
|---|---|
| `cv_preprocess.py` | Smooth and extract a shared feature dataset before splitting |
| `cv_train.py` | Fit repeated stratified random-split evaluations |
| `cv_evaluation.py` | Produce diagnostic plots, RF comparisons and statistical summaries |
| `cv_class_importance.py` | Mean absolute SHAP-style prediction contributions by class |

The random-split entry points require explicit opt-in:

```bash
# Linux/macOS, historical reproduction only
export CZU_ALLOW_LEGACY_RANDOM_SPLIT=1
python cv_scripts/cv_preprocess.py
python cv_scripts/cv_train.py
python cv_scripts/cv_evaluation.py --run-dir experiments_cv/<historical_run>
python cv_scripts/cv_class_importance.py --run-dir experiments_cv/<historical_run> --fold 1
```

```powershell
# Windows PowerShell, current session only
$env:CZU_ALLOW_LEGACY_RANDOM_SPLIT = '1'
```

The scripts default to `configs/cv_config.yaml`. Enabling the guard does not address leakage, unmatched tuning budgets or fold dependence. Historical t-test and McNemar outputs should not establish an independently validated algorithm advantage or temporal stability in the revision.

The class-importance and evaluation scripts implement different importance methods. Trace the actual plotting input before calling a manuscript figure permutation importance or SHAP. See the [source audit](../docs/validation-studio.md#what-the-source-code-audit-established).
