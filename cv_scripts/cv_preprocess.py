# MIT License — Copyright (c) 2026 Adrian F. Meyer
#
# Released under the MIT License. Provided "as is", without warranty.
#
# Citation requested:
# Pilská et al. (2026) Machine-Learning Classification of Red Deer Behaviour Using
# Multisensor Biologging: An XGBoost Approach. (in preparation)
"""Prepare raw data for cross-validated model training.

This mirrors ``preprocess.py`` but outputs a single feature dataset that can be
reused across multiple cross-validation folds.
"""

import os
import sys
from multiprocessing import freeze_support

import yaml
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from helpers.utils import (
    load_sensor_data,
    clean_numeric_columns,
    smooth_signal,
    extract_one_second_features,
)

DEFAULT_CONFIG = os.path.join("configs", "cv_config.yaml")


def main(config_path: str = DEFAULT_CONFIG) -> None:
    """Load raw CSV data, extract features and save full feature set."""
    from validation_studio.legacy import require_legacy_opt_in
    require_legacy_opt_in()

    print(f"🔍 Loading configuration from {config_path} so we know where the data lives…")
    with open(config_path) as f:
        cfg = yaml.safe_load(f)["cv_preprocess"]

    raw_path = cfg["raw_data_path"]
    features_out = cfg["features_output_path"]
    smoothing_window = cfg.get("smoothing_window", 5)
    smoothing_polyorder = cfg.get("smoothing_polyorder", 2)
    feature_duration = cfg.get("feature_duration", 1)

    nw = cfg.get("num_workers", -1)
    num_workers = os.cpu_count() if nw is None or int(nw) < 1 else int(nw)

    print(f"📂 Reading raw data from: {raw_path}")
    raw_df = load_sensor_data(raw_path, date_format="%d/%m/%Y")

    print(f"   Loaded {len(raw_df)} rows with columns: {list(raw_df.columns)}")
    print("\n--- Raw Data Summary ---")
    print(raw_df.describe(include="all"))

    numeric_cols = ["Acc_x sm", "Acc_y sm", "Acc_z sm", "Mag_x", "Mag_y", "Mag_z", "VeDBA"]
    raw_df = clean_numeric_columns(raw_df, numeric_cols)
    print("Applying Savitzky-Golay smoothing…")
    raw_df = smooth_signal(raw_df, numeric_cols, smoothing_window, smoothing_polyorder)
    print(f"Extracting {feature_duration}-second statistical features…")
    smoothed_cols = [f"smoothed_{c}" for c in numeric_cols]
    feature_df = extract_one_second_features(
        raw_df,
        smoothed_cols,
        num_workers=num_workers,
        duration=feature_duration,
        progress=True,
    )

    print(f"\nData after feature extraction: {len(feature_df)} rows")
    if "behavior" in feature_df.columns:
        print("Behavior counts after feature extraction:")
        print(feature_df["behavior"].value_counts())
    print("\n--- Feature Data Summary ---")
    print(feature_df.describe(include="all"))

    print("\nSaving the full feature dataset for cross-validation…")
    os.makedirs(os.path.dirname(features_out), exist_ok=True)
    feature_df.to_csv(features_out, index=False)
    print(
        "✅ Data preprocessed and saved.\n"
        f" → Feature file: {features_out}"
    )


if __name__ == "__main__":
    freeze_support()
    config_arg = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_CONFIG
    main(config_arg)
    print("🐗 Processing complete! 🦌")

