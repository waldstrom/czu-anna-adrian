# Red deer models

[Full cross-validation results and methods](../docs/full-cv.md) · [All candidate scores](overall.csv) · [Individual deer](animals.csv) · [Class performance](classes.csv) · [All 300 recording summaries](paper_series.csv) · [Scored intervals](paper_series.json)

| Directory | Sensors | Predictors | Behaviour set |
|---|---|---:|---|
| [motion-6](motion-6) | Accelerometer and magnetometer | 140 | Six, including Fast locomotion |
| [motion](motion) | Accelerometer and magnetometer | 140 | Seven, with separate Running and Trotting |
| [posture-no-mag-6](posture-no-mag-6) | Accelerometer | 107 | Six, including Fast locomotion |
| [posture-no-mag](posture-no-mag) | Accelerometer | 107 | Seven, with separate Running and Trotting |

Every directory pairs a native XGBoost `model.ubj` with a `model.json` containing its SHA-256, ordered predictors, training medians, label order, exact feature configuration, fit parameters and original provenance. Keep both files together. The booster requires the complete ordered feature vector. Use **Inference** in [Studio](../README.md) to transform sensor samples and predict. For programmatic inspection from the repository root in the Studio environment, use

```python
from validation_studio.study_models import load_model

bundle = load_model("motion-6")
print(bundle["classes"], len(bundle["feature_names"]))
```

These fits use all 103,135 eligible one-second windows from seven study animals. They force a known behaviour on each eligible prediction window. Probabilities may be uncalibrated. Check axes, units, tag placement and local accuracy before estimating time budgets. The [example timeline](paper_example.csv) instead uses predictions made while holding out the example animal.

![Held-out performance of six-class Motion](overview.png)
