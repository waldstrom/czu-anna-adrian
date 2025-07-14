"""Train and evaluate an XGBoost model with extensive console explanations."""

import os
import sys
import logging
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
    load_sensor_data,
    smooth_signal,
    downsample_to_1hz_median,
    extract_features,
    oversample_minority,
    clean_numeric_columns,
    enforce_min_duration,
)


def setup_logger(log_path: str) -> logging.Logger:
    """Configure a logger that prints messages to the console **and** a file."""

    logger = logging.getLogger("training")
    logger.setLevel(logging.INFO)

    fh = logging.FileHandler(log_path, mode="w")
    ch = logging.StreamHandler(sys.stdout)

    for h in (fh, ch):
        h.setFormatter(logging.Formatter("%(message)s"))

    logger.handlers = [fh, ch]
    return logger


def main() -> None:
    # Load the configuration file which tells us where data is stored and how to
    # set up the model. Think of this as the recipe for the whole pipeline.
    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)

    # All results will be stored in a fresh experiment folder so nothing gets
    # accidentally overwritten.
    exp_dir = create_experiment_folder(cfg["experiment"]["base_dir"])
    logger = setup_logger(os.path.join(exp_dir, "logs", "training_log.txt"))
    log = logger.info

    log("--- Starting Animal Behavior Classification Pipeline ---\n")

    # ------------------------------------------------------------------
    # 1. Load and process training data
    # ------------------------------------------------------------------
    train_path = cfg["data"]["raw_data_path"]
    log(f"--- 1. Loading and Processing Training Data: {train_path} ---")
    log("Reading the raw CSV and parsing timestamps…")
    train_df = load_sensor_data(train_path, date_format="%d/%m/%Y")

    columns = ["Acc_x sm", "Acc_y sm", "Acc_z sm", "Mag_x", "Mag_y", "Mag_z", "VeDBA"]
    log("Applying smoothing to remove sensor noise…")
    train_df = smooth_signal(
        train_df, columns, cfg["model"]["smoothing_window"], cfg["model"]["smoothing_polyorder"]
    )
    log("Downsampling to 1 Hz so each second has a single summary row…")
    train_df = downsample_to_1hz_median(train_df)
    log("\nTraining data behavior counts (1Hz):")
    log(train_df["behavior"].value_counts())

    log("Extracting statistical features from each short window of data…")
    X, y, _ = extract_features(train_df, cfg["model"]["feature_window"])
    feature_order = X.columns.tolist()
    log("Encoding behavior labels into numbers the model can understand…")
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    # ------------------------------------------------------------------
    # 2. Train model
    # ------------------------------------------------------------------
    log("\n--- 2. Training Model (XGBoost) ---")
    log("Class distribution before oversampling (encoded):")
    log(pd.Series(y_encoded).value_counts())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, stratify=y_encoded, test_size=0.35, random_state=42
    )
    overs_cfg = cfg.get("model", {}).get("oversampling", {})
    os_enabled = overs_cfg.get("enabled", True)
    os_mode = overs_cfg.get("mode", "strict")
    os_ratio = overs_cfg.get("moderate_ratio", 1.0)

    log("Balancing classes so rare behaviors are learned just as well…")
    X_train_bal, y_train_bal = oversample_minority(
        X_train,
        y_train,
        enabled=os_enabled,
        strategy=os_mode,
        ratio=os_ratio,
    )

    log("Class distribution after oversampling (encoded):")
    log(pd.Series(y_train_bal, name="label").value_counts())

    log("Training the XGBoost model — this may take a moment…")
    model = XGBClassifier(**cfg["model"]["xgboost_params"])
    model.fit(X_train_bal, y_train_bal)

    model_path = os.path.join(exp_dir, "models", "xgb_model.json")
    model.save_model(model_path)
    np.save(os.path.join(exp_dir, "models", "classes.npy"), le.classes_)
    np.save(os.path.join(exp_dir, "models", "feature_names.npy"), feature_order)
    log(f"Model saved to {model_path}")

    # evaluation
    y_pred = model.predict(X_test)

    log("\n--- Model Evaluation ---")
    log("The following metrics tell us how well the model performs on unseen data:")
    log(f"Accuracy: {accuracy_score(y_test, y_pred):.3f}\n")
    log("Confusion Matrix:")
    log(pd.DataFrame(confusion_matrix(y_test, y_pred), index=le.classes_, columns=le.classes_))
    log("\nClassification Report:")
    log(classification_report(y_test, y_pred, target_names=le.classes_))

    # ------------------------------------------------------------------
    # 3. Load prediction data
    # ------------------------------------------------------------------
    pred_path = cfg["inference"]["input_file"]
    log(
        f"\n--- 3. Loading and Processing Prediction Data: {pred_path} ---"
    )
    log("This dataset is used just for generating example predictions.")
    pred_df = load_sensor_data(pred_path, date_format="%m/%d/%Y")
    pred_df = clean_numeric_columns(pred_df, columns)

    # ------------------------------------------------------------------
    # 4. Predict behaviors on new data
    # ------------------------------------------------------------------
    log("\n--- 4. Predicting Behaviors on New Data ---")
    log("Applying the same preprocessing steps as before to the prediction data…")
    pred_df = smooth_signal(
        pred_df, columns, cfg["model"]["smoothing_window"], cfg["model"]["smoothing_polyorder"]
    )
    pred_df = downsample_to_1hz_median(pred_df)
    X_inf, _, timestamps = extract_features(pred_df, cfg["model"]["feature_window"])
    X_inf = X_inf[feature_order]
    log("Running the model to get a behavior prediction for each time window…")
    preds_encoded = model.predict(X_inf)
    behaviors = le.inverse_transform(preds_encoded)
    results = pd.DataFrame({"timestamp": timestamps, "predicted_behavior": behaviors})

    min_dur = (
        pd.read_csv(cfg["data"]["min_duration_path"])\
        .set_index("Behaviour")["min_duration_sec"]\
        .to_dict()
    )
    log("Applying minimum-duration rules to smooth out short bursts of behavior…")
    final = enforce_min_duration(results, min_dur)
    expanded = pd.DataFrame([row for _, row in final.iterrows() for _ in range(10)])

    out_path = cfg["inference"]["output_file"].replace("<timestamp>", os.path.basename(exp_dir))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    expanded.to_csv(out_path, sep=";", index=False)
    log(f"Predictions saved to {out_path}")


if __name__ == "__main__":
    main()

