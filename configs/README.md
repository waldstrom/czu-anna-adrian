# Configuration files

This folder stores all YAML configuration files.

## Contents

- `config.yaml`: Main pipeline configuration for preprocessing, training,
  inference, and tuning.
- `cv_config.yaml`: Cross-validation configuration.
- `advanced-config.yaml`: Additional configuration template with extended
  settings.

## Usage

Most scripts default to these paths, for example:

```bash
python pipeline_scripts/train.py configs/config.yaml
```
