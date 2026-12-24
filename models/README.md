# Red deer models

[Full cross-validation results and methods](../docs/full-cv.md) · [All candidate scores](overall.csv) · [Individual deer](animals.csv) · [Class performance](classes.csv) · [All 300 recording summaries](paper_series.csv) · [Scored intervals](paper_series.json)

| Directory | Sensors | Predictors | Behaviour set |
|---|---|---:|---|
| [motion-6](motion-6) | Accelerometer and magnetometer | 140 | Six, including Fast locomotion |
| [motion](motion) | Accelerometer and magnetometer | 140 | Seven, with separate Running and Trotting |
| [posture-no-mag-6](posture-no-mag-6) | Accelerometer | 107 | Six, including Fast locomotion |
| [posture-no-mag](posture-no-mag) | Accelerometer | 107 | Seven, with separate Running and Trotting |

Every directory pairs a native XGBoost `model.ubj` with a `model.json` containing its SHA-256, ordered predictors, training medians, label order, exact feature configuration, fit parameters and original provenance. Keep both files together. The booster requires the complete ordered feature vector. Use **Apply model** in [Deer Studio](../README.md) to transform sensor samples and predict. For programmatic inspection from the repository root in the Studio environment, use

```python
from deer_studio.study_models import load_model

bundle = load_model("motion-6")
print(bundle["classes"], len(bundle["feature_names"]))
```

These fits use all 103,135 eligible one-second windows from seven study animals. They force a known behaviour on each eligible prediction window. Probabilities may be uncalibrated. Check axes, units, tag placement and local accuracy before estimating time budgets. The [example timeline](paper_example.csv) instead uses predictions made while holding out the example animal.

![Held-out performance of six-class Motion](overview.png)


## Held-out probabilities and ROC AUC

The [candidate](roc_auc/overall.csv), [behaviour](roc_auc/classes.csv) and [animal](roc_auc/animals.csv) tables use the original outer folds. Join them to the other study files on `model_id` (called `id` in `overall.csv`). The [out-of-fold tables](oof/) contain all 20 candidates’ scores for each held-out second. See [how to read one candidate](../REPRODUCIBILITY.md#read-one-candidate) and [verify the ROC AUC results](../REPRODUCIBILITY.md#roc-auc).

## Check the predictors and results

The [Motion dictionary](../docs/continuous-context-feature-definitions.csv) and [Relative posture dictionary](../docs/posture-feature-definitions.csv) list the exact predictors in model order for the six- and seven-class versions. The two other dictionaries describe the [raw motion](../docs/raw-motion-feature-definitions.csv) and [104-feature context](../docs/multitemporal-feature-definitions.csv) experiments. Those variants are separate from the four fitted packages.

The [TreeSHAP report](sensor_shap.json) gives each predictor’s mean absolute contribution to each class score for the four final fits. [Explore the charts and download tables](../docs/full-cv.md#feature-importance-by-behaviour) to compare sensors, feature families and window widths. For the change in macro F1 when predictors were shuffled on held-out animals, use [permutation importance](importance.csv).

Run `python scripts/verify_results.py` in the project root to check the held-out timelines and scores using standard Python. To check the fitted weights, run `python -m pytest tests/test_study_models.py` in the [test environment](../docs/testing.md).

The [Deer Studio Scientific Use License 1.0](../LICENSE) covers all four model packages, the study tables, predictions and other machine-readable results, and the [bundled datasets](../example_data/README.md). Scientific use is free and unlimited. Commercial use, including commercial SaaS, is reserved to Adrian F. Meyer and Anna Pilská. Anyone else needs written permission from both. Standalone research figures are excluded.
