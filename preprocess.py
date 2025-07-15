"""Prepare raw data for model training and testing with plenty of context.

This script reads the location of the raw CSV file from ``config.yaml``, splits
the data into a training and a testing portion and saves them to disk.  
"""

import os
import yaml
import pandas as pd
from sklearn.model_selection import train_test_split

from helpers.utils import (
    load_sensor_data,
    clean_numeric_columns,
    smooth_signal,
    downsample_to_1hz_median,
)

print("🔍 Loading configuration from config.yaml so we know where the data lives…")
with open("config.yaml") as f:
    cfg = yaml.safe_load(f)["preprocess"]

raw_path = cfg["raw_data_path"]
train_out = cfg["train_output_path"]
test_out = cfg["test_output_path"]
test_size = cfg.get("test_size", 0.15)
smoothing_window = cfg.get("smoothing_window", 5)
smoothing_polyorder = cfg.get("smoothing_polyorder", 2)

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
print("Downsampling to 1 Hz with median aggregation…")
raw_df = downsample_to_1hz_median(raw_df)

print(f"\nData after smoothing and downsampling: {len(raw_df)} rows")
if "behavior" in raw_df.columns:
    print("Behavior counts after downsampling:")
    print(raw_df["behavior"].value_counts())
print("\n--- Processed Data Summary ---")
print(raw_df.describe(include='all'))

print(
    f"\nNow splitting into train and test sets (test size={test_size})…"
)

stratify = raw_df["behavior"] if "behavior" in raw_df.columns else None
train_df, test_df = train_test_split(
    raw_df,
    test_size=test_size,
    random_state=42,
    stratify=stratify,
)

print(f"Training rows: {len(train_df)} | Test rows: {len(test_df)}")
if "behavior" in raw_df.columns:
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
