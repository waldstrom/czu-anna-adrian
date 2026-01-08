# Example model

This folder contains a pre-trained example model and sample outputs.

## Subfolders

- `models/`: Model artifacts (`xgb_model.json`, `classes.npy`, `feature_names.npy`).
- `metrics/`: Example evaluation outputs.
- `predictions/`: Example inference outputs.

## Usage

Use `example_model/models/xgb_model.json` as `inference.weights_path` in a
config file to run inference on the example data.
