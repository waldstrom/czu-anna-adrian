"""Generate an ethogram (behavior timeline) with step-by-step explanations."""

import os
import yaml
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder

from helpers.utils import (
    smooth_signal,
    downsample_to_1hz_median,
    extract_features,
    enforce_min_duration,
)

print("🔍 Reading configuration for inference…")
with open("config.yaml") as f:
    cfg = yaml.safe_load(f)

print(f"📄 Loading data to predict from: {cfg['inference']['input_file']}")
df = pd.read_csv(cfg["inference"]["input_file"], parse_dates=["timestamp"])
COLUMNS_TO_SMOOTH = ['Acc_x sm', 'Acc_y sm', 'Acc_z sm', 'Mag_x', 'Mag_y', 'Mag_z', 'VeDBA']

print("Applying smoothing filter to reduce noise…")
df_smoothed = smooth_signal(df, COLUMNS_TO_SMOOTH, cfg['model']['smoothing_window'], cfg['model']['smoothing_polyorder'])
print("Downsampling to 1 Hz…")
df_processed = downsample_to_1hz_median(df_smoothed)

print("Extracting features used by the model…")
X_infer, _, timestamps = extract_features(df_processed, cfg['model']['feature_window'])

feature_path = os.path.join(os.path.dirname(cfg['inference']['weights_path']), 'feature_names.npy')
if os.path.exists(feature_path):
    feature_order = np.load(feature_path, allow_pickle=True)
    X_infer = X_infer.reindex(columns=feature_order, fill_value=0)

print("Loading trained model from disk…")
model = XGBClassifier()
model.load_model(cfg["inference"]["weights_path"])

# load label classes saved during training
classes_path = os.path.join(os.path.dirname(cfg["inference"]["weights_path"]), "classes.npy")
le = LabelEncoder()
le.classes_ = np.load(classes_path)
print("Label classes loaded:", list(le.classes_))

print("Running inference to classify each window…")
preds_encoded = model.predict(X_infer)
behaviors = le.inverse_transform(preds_encoded)

results = pd.DataFrame({'timestamp': timestamps, 'predicted_behavior': behaviors})

min_durations = pd.read_csv(cfg["data"]["min_duration_path"]).set_index('Behaviour')['min_duration_sec'].to_dict()
print("Ensuring predicted behaviors last at least the minimum duration…")
final_results = enforce_min_duration(results, min_durations)

# ensure rows are strictly ordered in time before expanding
final_results = final_results.sort_values("timestamp").reset_index(drop=True)

final_results_expanded = pd.DataFrame([
    row for _, row in final_results.iterrows() for _ in range(10)
])

final_results_expanded.to_csv(cfg["inference"]["output_file"], sep=";", index=False)
print(f"✅ Ethogram generated and saved to {cfg['inference']['output_file']}")
