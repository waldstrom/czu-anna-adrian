import os
import yaml
import pandas as pd
from sklearn.model_selection import train_test_split

from helpers.utils import load_sensor_data

with open('config.yaml') as f:
    cfg = yaml.safe_load(f)

raw_path = cfg['data']['raw_data_path']
train_out = cfg['data']['train_output_path']
test_out = cfg['data']['test_output_path']

# Load raw data (assume day-first dates by default)
raw_df = load_sensor_data(raw_path, date_format='%d/%m/%Y')

stratify = raw_df['behavior'] if 'behavior' in raw_df.columns else None
train_df, test_df = train_test_split(
    raw_df, test_size=0.2, random_state=42, stratify=stratify
)

os.makedirs(os.path.dirname(train_out), exist_ok=True)
train_df.to_csv(train_out, index=False)
test_df.to_csv(test_out, index=False)
print('✅ Data preprocessed and saved.')
