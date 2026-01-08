# Model artifacts

This folder stores the trained model and its companion files:

- `xgb_model.json`: XGBoost model weights.
- `classes.npy`: Class label encoding.
- `feature_names.npy`: Feature ordering used at training time.

Point `inference.weights_path` at `xgb_model.json` and keep the companion files
in the same directory.
