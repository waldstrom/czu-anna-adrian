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

with open("config.yaml") as f:
    cfg = yaml.safe_load(f)

df = pd.read_csv(cfg["inference"]["input_file"], parse_dates=['timestamp'])
COLUMNS_TO_SMOOTH = ['Acc_x sm', 'Acc_y sm', 'Acc_z sm', 'Mag_x', 'Mag_y', 'Mag_z', 'VeDBA']

df_smoothed = smooth_signal(df, COLUMNS_TO_SMOOTH, cfg['model']['smoothing_window'], cfg['model']['smoothing_polyorder'])
df_processed = downsample_to_1hz_median(df_smoothed)

X_infer, _, timestamps = extract_features(df_processed, cfg['model']['feature_window'])

model = XGBClassifier()
model.load_model(cfg["inference"]["weights_path"])

# load label classes saved during training
classes_path = os.path.join(os.path.dirname(cfg["inference"]["weights_path"]), "classes.npy")
le = LabelEncoder()
le.classes_ = np.load(classes_path)

preds_encoded = model.predict(X_infer)
behaviors = le.inverse_transform(preds_encoded)

results = pd.DataFrame({'timestamp': timestamps, 'predicted_behavior': behaviors})

min_durations = pd.read_csv(cfg["data"]["min_duration_path"]).set_index('Behaviour')['min_duration_sec'].to_dict()
final_results = enforce_min_duration(results, min_durations)

final_results_expanded = pd.DataFrame([
    row for _, row in final_results.iterrows() for _ in range(10)
])

final_results_expanded.to_csv(cfg["inference"]["output_file"], sep=';', index=False)
print("✅ Ethogram generated and saved.")
