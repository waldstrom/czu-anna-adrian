"""Prepare raw data for model training and testing with plenty of context.

This script reads the location of the raw CSV file from ``config.yaml``, splits
the data into a training and a testing portion and saves them to disk.  
"""

import os
import yaml
import pandas as pd
from sklearn.model_selection import train_test_split

from helpers.utils import load_sensor_data

print("🔍 Loading configuration from config.yaml so we know where the data lives…")
with open("config.yaml") as f:
    cfg = yaml.safe_load(f)["preprocess"]

raw_path = cfg["raw_data_path"]
train_out = cfg["train_output_path"]
test_out = cfg["test_output_path"]
test_size = cfg.get("test_size", 0.15)

print(f"📂 Reading raw data from: {raw_path}")
# test_size is the proportion reserved for testing
# Load raw data (assume day-first dates by default)
raw_df = load_sensor_data(raw_path, date_format="%d/%m/%Y")
print(
    f"   Loaded {len(raw_df)} rows. Now splitting into train and test sets (test size={test_size})…"
)

stratify = raw_df["behavior"] if "behavior" in raw_df.columns else None
train_df, test_df = train_test_split(
    raw_df,
    test_size=test_size,
    random_state=42,
    stratify=stratify,
)

print("   Saving the split datasets so they can be used later on…")
os.makedirs(os.path.dirname(train_out), exist_ok=True)
train_df.to_csv(train_out, index=False)
test_df.to_csv(test_out, index=False)
print("✅ Data preprocessed and saved. \n → Training file: {} \n → Test file: {}".format(train_out, test_out))
