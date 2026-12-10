# MIT License — Copyright (c) 2026 Adrian F. Meyer
#
# Released under the MIT License. Provided "as is", without warranty.
#
# Citation requested:
# Pilská et al. (2026) Machine-Learning Classification of Red Deer Behaviour Using
# Multisensor Biologging: An XGBoost Approach. (in preparation)
"""Prepare raw data for model training and testing with plenty of context.

This script reads the location of the raw CSV file from ``configs/config.yaml``,
splits the data into a training and a testing portion and saves them to disk.
"""

import os
import sys
from multiprocessing import freeze_support

import yaml
import pandas as pd
from sklearn.model_selection import train_test_split

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from helpers.utils import (
    load_sensor_data,
    clean_numeric_columns,
    smooth_signal,
    extract_one_second_features,
)

DEFAULT_CONFIG = os.path.join("configs", "config.yaml")


def main(config_path: str = DEFAULT_CONFIG) -> None:
    """Load raw CSV data, extract features and split into train/test files."""
    from validation_studio.legacy import require_legacy_opt_in
    require_legacy_opt_in()

    print(f"🔍 Loading configuration from {config_path} so we know where the data lives…")
    with open(config_path) as f:
        cfg = yaml.safe_load(f)["preprocess"]

    raw_path = cfg["raw_data_path"]
    train_out = cfg["train_output_path"]
    test_out = cfg["test_output_path"]
    test_size = cfg.get("test_size", 0.15)
    smoothing_window = cfg.get("smoothing_window", 5)
    smoothing_polyorder = cfg.get("smoothing_polyorder", 2)
    # number of seconds to aggregate when computing features
    feature_duration = cfg.get("feature_duration", 1)

    nw = cfg.get("num_workers", -1)
    num_workers = os.cpu_count() if nw is None or int(nw) < 1 else int(nw)

    print(f"📂 Reading raw data from: {raw_path}")
    # test_size is the proportion reserved for testing
    # Load raw data (assume day-first dates by default)
    raw_df = load_sensor_data(raw_path, date_format="%d/%m/%Y")

    print(f"   Loaded {len(raw_df)} rows with columns: {list(raw_df.columns)}")
    print("\n--- Raw Data Summary ---")
    print(raw_df.describe(include='all'))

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
    print(feature_df.describe(include='all'))

    print(
        f"\nNow splitting into train and test sets (test size={test_size})…"
    )

    stratify = feature_df["behavior"] if "behavior" in feature_df.columns else None
    train_df, test_df = train_test_split(
        feature_df,
        test_size=test_size,
        random_state=42,
        stratify=stratify,
    )

    print(f"Training rows: {len(train_df)} | Test rows: {len(test_df)}")
    if "behavior" in feature_df.columns:
        print("Train behavior counts:")
        print(train_df["behavior"].value_counts())
        print("Test behavior counts:")
        print(test_df["behavior"].value_counts())

    print("   Saving the split datasets so they can be used later on…")
    os.makedirs(os.path.dirname(train_out), exist_ok=True)
    train_df.to_csv(train_out, index=False)
    test_df.to_csv(test_out, index=False)
    print(
        "✅ Data preprocessed and saved.\n"
        f" → Training file: {train_out}\n"
        f" → Test file: {test_out}"
    )


if __name__ == "__main__":
    freeze_support()
    config_arg = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_CONFIG
    main(config_arg)
    print("🐗 Processing complete! 🦌")

