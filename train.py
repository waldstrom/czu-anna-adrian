import os
import sys
import yaml
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    confusion_matrix,
)
from xgboost import XGBClassifier

from helpers.utils import (
    create_experiment_folder,
    smooth_signal,
    downsample_to_1hz_median,
    extract_features,
    oversample_minority,
)

with open("config.yaml") as f:
    config = yaml.safe_load(f)

exp_folder = create_experiment_folder(config["experiment"]["base_dir"])
sys.stdout = open(os.path.join(exp_folder, "logs", "training_log.txt"), "w")

print("✅ Training started")

train_df = pd.read_csv(config['data']['train_output_path'], parse_dates=['timestamp'])

COLUMNS_TO_SMOOTH = ['Acc_x sm', 'Acc_y sm', 'Acc_z sm', 'Mag_x', 'Mag_y', 'Mag_z', 'VeDBA']
train_smoothed = smooth_signal(train_df, COLUMNS_TO_SMOOTH, config['model']['smoothing_window'], config['model']['smoothing_polyorder'])
train_processed = downsample_to_1hz_median(train_smoothed)

X, y, _ = extract_features(train_processed, config['model']['feature_window'])
le = LabelEncoder()
y_encoded = le.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, stratify=y_encoded, test_size=0.35, random_state=42
)

X_train_bal, y_train_bal = oversample_minority(X_train, y_train)

model = XGBClassifier(**config['model']['xgboost_params'])
model.fit(X_train_bal, y_train_bal)

model.save_model(os.path.join(exp_folder, "models", "xgb_model.json"))
# save label encoder classes for inference
np.save(os.path.join(exp_folder, "models", "classes.npy"), le.classes_)
print("✅ Model trained and saved.")

y_pred = model.predict(X_test)
print("✅ Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=le.classes_))

cm = confusion_matrix(y_test, y_pred)
pd.DataFrame(cm, index=le.classes_, columns=le.classes_).to_csv(os.path.join(exp_folder, "metrics", "confusion_matrix.csv"))

sys.stdout.close()
