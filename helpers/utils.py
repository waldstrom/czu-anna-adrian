# helpers/utils.py

import os
from datetime import datetime

def create_experiment_folder(base_dir):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_path = os.path.join(base_dir, f"experiment_{timestamp}")
    os.makedirs(exp_path, exist_ok=True)
    for sub in ["logs", "models", "metrics", "plots"]:
        os.makedirs(os.path.join(exp_path, sub), exist_ok=True)
    return exp_path


from scipy.signal import savgol_filter

def smooth_signal(df, columns, window_size, poly_order):
    df_smoothed = df.copy()
    for col in columns:
        df_smoothed[f'smoothed_{col}'] = savgol_filter(df[col], window_size, poly_order)
    return df_smoothed

def downsample_to_1hz_median(df):
    df['second'] = df['timestamp'].dt.floor('S')
    return df.groupby('second').median().reset_index().rename(columns={'second':'timestamp'})

def extract_features(df, window_size):
    features, behaviors, timestamps = [], [], []
    for i in range(0, len(df)-window_size+1, window_size):
        window = df.iloc[i:i+window_size]
        features.append(window.mean().to_dict())
        behaviors.append(window['Category'].mode()[0])
        timestamps.append(window['timestamp'].iloc[0])
    return pd.DataFrame(features), behaviors, timestamps

def oversample_minority(X, y):
    df = X.copy(); df['y'] = y
    max_size = df['y'].value_counts().max()
    return pd.concat([grp.sample(max_size, replace=True) for _, grp in df.groupby('y')]).drop(columns='y'), df['y']

def enforce_min_duration(df, min_duration):
    df['group'] = (df.predicted_behavior != df.predicted_behavior.shift()).cumsum()
    corrected = df.copy()
    for grp, data in df.groupby('group'):
        behav = data.predicted_behavior.iloc[0]
        if len(data) < min_duration.get(behav, 1):
            corrected.loc[data.index, 'predicted_behavior'] = corrected.predicted_behavior.iloc[max(0, data.index[0]-1)]
    return corrected.drop('group', axis=1)
