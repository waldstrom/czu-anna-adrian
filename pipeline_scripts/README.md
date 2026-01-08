# Pipeline scripts

This folder holds the primary end-to-end pipeline entry points.

## Scripts

- `preprocess.py`: Prepare raw data into train/test feature CSVs.
- `train.py`: Train the XGBoost model and write experiment artifacts.
- `inference.py`: Run inference to generate ethograms.

## Usage

Run scripts from the repository root so relative paths resolve correctly:

```bash
python pipeline_scripts/preprocess.py
python pipeline_scripts/train.py
python pipeline_scripts/inference.py
```

Each script defaults to `configs/config.yaml`, but you can pass a custom
configuration path as the first argument.
