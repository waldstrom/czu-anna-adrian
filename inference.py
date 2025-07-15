"""Generate an ethogram (behavior timeline) with step-by-step explanations."""

import os
import sys
from multiprocessing import freeze_support

import yaml
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder

from helpers.utils import (
    load_sensor_data,
    smooth_signal,
    extract_one_second_features,
    enforce_min_duration,
    clean_numeric_columns,
    plot_hourly_comparison,
)

def main(config_path: str = "config.yaml") -> None:
    """Run inference to generate an ethogram using a trained model."""

    print("🔍 Reading configuration for inference…")
    with open(config_path) as f:
        cfg = yaml.safe_load(f)["inference"]

    print(f"📄 Loading data to predict from: {cfg['input_file']}")
    df = load_sensor_data(cfg["input_file"], date_format="%d/%m/%Y")
    COLUMNS_TO_SMOOTH = [
        "Acc_x sm",
        "Acc_y sm",
        "Acc_z sm",
        "Mag_x",
        "Mag_y",
        "Mag_z",
        "VeDBA",
    ]
    df = clean_numeric_columns(df, COLUMNS_TO_SMOOTH)

    print("Applying smoothing filter to reduce noise…")
    df_smoothed = smooth_signal(
        df,
        COLUMNS_TO_SMOOTH,
        cfg["smoothing_window"],
        cfg["smoothing_polyorder"],
    )
    print("Extracting 1-second statistical features…")
    smoothed_cols = [f"smoothed_{c}" for c in COLUMNS_TO_SMOOTH]
    features_df = extract_one_second_features(
        df_smoothed,
        smoothed_cols,
        num_workers=os.cpu_count(),
        progress=True,
    )
    X_infer = features_df.drop(columns=["behavior", "timestamp"], errors="ignore")
    timestamps = features_df["timestamp"]

    feature_path = os.path.join(os.path.dirname(cfg["weights_path"]), "feature_names.npy")
    if os.path.exists(feature_path):
        feature_order = np.load(feature_path, allow_pickle=True)
        X_infer = X_infer.reindex(columns=feature_order, fill_value=0)

    print("Loading trained model from disk…")
    model = XGBClassifier()
    model.load_model(cfg["weights_path"])

    # load label classes saved during training
    classes_path = os.path.join(os.path.dirname(cfg["weights_path"]), "classes.npy")
    le = LabelEncoder()
    le.classes_ = np.load(classes_path, allow_pickle=True)
    print("Label classes loaded:", list(le.classes_))

    print("Running inference to classify each window…")
    preds_encoded = model.predict(X_infer)
    behaviors = le.inverse_transform(preds_encoded)

    results = pd.DataFrame({"timestamp": timestamps, "predicted_behavior": behaviors})

    min_durations = (
        pd.read_csv(cfg["min_duration_path"])
        .set_index("Behaviour")["min_duration_sec"]
        .to_dict()
    )
    print("Ensuring predicted behaviors last at least the minimum duration…")
    final_results = enforce_min_duration(results, min_durations)

# ensure rows are strictly ordered in time before expanding
    final_results = final_results.sort_values("timestamp").reset_index(drop=True)

    final_results.to_csv(cfg["output_file"], sep=";", index=False)
    print(f"✅ Ethogram generated and saved to {cfg['output_file']}")

    if "behavior" in features_df.columns:
        comp_df = features_df[["timestamp", "behavior"]].copy()
        comp_df["predicted_behavior"] = final_results["predicted_behavior"]
        pdf_path = cfg.get("comparison_plot_path", "hourly_comparison.pdf")
        print(f"Creating hourly comparison plot at {pdf_path}…")
        plot_hourly_comparison(comp_df, pdf_path)


if __name__ == "__main__":
    freeze_support()
    config_arg = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    main(config_arg)
