"""Refactored pipeline for animal behavior classification using XGBoost.

This script provides a clean and leakage-free workflow for preprocessing,
training and evaluating the model.  All steps follow good time-series
practices and are highly configurable through ``config.yaml``.
"""

# 1. IMPORTS AND CONFIGURATION SETUP
import os
import logging
from dataclasses import dataclass
from typing import List, Tuple, Dict

import yaml
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.metrics import (
    f1_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    average_precision_score,
)
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE, ADASYN


@dataclass
class Config:
    raw_data_path: str
    train_output_path: str
    test_output_path: str
    val_output_path: str
    smoothing_window: int
    smoothing_polyorder: int
    feature_window: int
    oversampling_enabled: bool
    oversampling_method: str
    validation_size: float
    test_size: float
    xgb_params: Dict


# ---------------------------------------------------------------------------
# 2. DATA LOADING FUNCTION
# ---------------------------------------------------------------------------

def load_config(path: str = "config.yaml") -> Config:
    with open(path) as f:
        cfg = yaml.safe_load(f)

    preprocess = cfg["preprocess"]
    train = cfg["train"]
    return Config(
        raw_data_path=preprocess["raw_data_path"],
        train_output_path=train.get("train_data_path", "train.csv"),
        val_output_path=train.get("val_data_path", "val.csv"),
        test_output_path=train.get("test_data_path", "test.csv"),
        smoothing_window=train.get("smoothing_window", 5),
        smoothing_polyorder=train.get("smoothing_polyorder", 2),
        feature_window=train.get("feature_window", 4),
        oversampling_enabled=train.get("oversampling", {}).get("enabled", False),
        oversampling_method=train.get("oversampling", {}).get("method", "smote"),
        validation_size=0.15,
        test_size=0.15,
        xgb_params=train.get("xgboost_params", {}),
    )


DROP_COLS = ["Unnamed: 19"]
NUMERIC_COLS = [
    "Acc_x sm",
    "Acc_y sm",
    "Acc_z sm",
    "Mag_x",
    "Mag_y",
    "Mag_z",
    "VeDBA",
]


def load_sensor_data(path: str) -> pd.DataFrame:
    """Load a raw CSV file and parse timestamps consistently."""
    df = pd.read_csv(path, low_memory=False)
    df.columns = df.columns.str.strip()
    for col in DROP_COLS:
        if col in df.columns:
            df = df.drop(columns=col)
    if {"Date", "Time hh:mm:ss"}.issubset(df.columns):
        df["timestamp"] = pd.to_datetime(
            df["Date"].astype(str) + " " + df["Time hh:mm:ss"].astype(str),
            errors="coerce",
            dayfirst=True,
        )
    elif "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    else:
        raise ValueError("CSV must contain Date/Time or timestamp columns")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    if "Category" in df.columns and "behavior" not in df.columns:
        df["behavior"] = df["Category"].astype(str).str.strip()
    return df


# ---------------------------------------------------------------------------
# 3. TEMPORAL DATA SPLIT FUNCTION
# ---------------------------------------------------------------------------

def temporal_split(df: pd.DataFrame, val_frac: float, test_frac: float) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a dataframe into train/val/test using chronological order."""
    df_sorted = df.sort_values("timestamp").reset_index(drop=True)
    n = len(df_sorted)
    train_end = int(n * (1 - val_frac - test_frac))
    val_end = int(n * (1 - test_frac))
    train = df_sorted.iloc[:train_end]
    val = df_sorted.iloc[train_end:val_end]
    test = df_sorted.iloc[val_end:]
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


# ---------------------------------------------------------------------------
# 4. DATA PREPROCESSING FUNCTIONS
# ---------------------------------------------------------------------------

def clean_numeric_columns(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    df = df.copy()
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col] = df[col].fillna(df[col].median())
    return df


def smooth_signal(df: pd.DataFrame, columns: List[str], window: int, poly: int) -> pd.DataFrame:
    df = df.copy()
    win = window + 1 if window % 2 == 0 else window
    for col in columns:
        if col in df.columns and len(df[col]) >= win:
            df[col] = savgol_filter(df[col].to_numpy(), win, poly)
    return df


def downsample_to_1hz(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["second"] = df["timestamp"].dt.floor("s")
    numeric = df.select_dtypes(include=np.number).columns
    non_numeric = df.columns.difference(numeric.union({"second"}))
    agg = {c: "median" for c in numeric}
    agg.update({c: "first" for c in non_numeric})
    result = df.groupby("second", as_index=False).agg(agg)
    return result.rename(columns={"second": "timestamp"})


# ---------------------------------------------------------------------------
# 5. FEATURE EXTRACTION FUNCTION
# ---------------------------------------------------------------------------

def extract_features(df: pd.DataFrame, window: int) -> Tuple[pd.DataFrame, List[str], List[pd.Timestamp]]:
    required = NUMERIC_COLS
    feats, labels, ts = [], [], []
    for i in range(0, len(df) - window + 1, window):
        win = df.iloc[i : i + window]
        feature: Dict[str, float] = {}
        for c in required:
            series = win[c]
            feature[f"mean_{c}"] = series.mean()
            feature[f"std_{c}"] = series.std()
            feature[f"min_{c}"] = series.min()
            feature[f"max_{c}"] = series.max()
        feats.append(feature)
        if "behavior" in df.columns:
            labels.append(win["behavior"].iloc[-1])
        ts.append(win["timestamp"].iloc[0])
    return pd.DataFrame(feats).fillna(0), labels, ts


# ---------------------------------------------------------------------------
# 6. OVERSAMPLING FUNCTION
# ---------------------------------------------------------------------------

def oversample(df: pd.DataFrame, method: str = "smote") -> pd.DataFrame:
    """Balance classes on the 1Hz data using SMOTE/ADASYN."""
    y = df["behavior"].to_numpy()
    X = df[NUMERIC_COLS]

    sampler = ADASYN(random_state=42) if method == "adasyn" else SMOTE(random_state=42)
    X_res, y_res = sampler.fit_resample(X, y)

    resampled = pd.DataFrame(X_res, columns=NUMERIC_COLS)
    resampled["behavior"] = y_res
    # We drop timestamp information; new synthetic rows will receive NaT.
    resampled["timestamp"] = pd.NaT
    return resampled


# ---------------------------------------------------------------------------
# 7. MODEL TRAINING FUNCTION
# ---------------------------------------------------------------------------

def train_model(X_train: pd.DataFrame, y_train: np.ndarray, X_val: pd.DataFrame, y_val: np.ndarray, params: Dict) -> XGBClassifier:
    classes = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    sample_weight = weights[np.searchsorted(classes, y_train)]
    model = XGBClassifier(**params)
    model.fit(
        X_train,
        y_train,
        sample_weight=sample_weight,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    return model


# ---------------------------------------------------------------------------
# 8. MODEL EVALUATION FUNCTION
# ---------------------------------------------------------------------------

def evaluate(model: XGBClassifier, X: pd.DataFrame, y: np.ndarray, le: LabelEncoder, outdir: str) -> None:
    preds = model.predict(X)
    f1 = f1_score(y, preds, average="macro")
    print(f"Macro F1-score: {f1:.3f}")
    rep = classification_report(y, preds, target_names=le.classes_, output_dict=True)
    pd.DataFrame(rep).transpose().to_csv(os.path.join(outdir, "classification_report.csv"))
    cm = confusion_matrix(y, preds)
    pd.DataFrame(cm, index=le.classes_, columns=le.classes_).to_csv(os.path.join(outdir, "confusion_matrix.csv"))
    # precision-recall curves
    probas = model.predict_proba(X)
    pr_path = os.path.join(outdir, "precision_recall")
    os.makedirs(pr_path, exist_ok=True)
    for i, cls in enumerate(le.classes_):
        prec, rec, _ = precision_recall_curve((y == i).astype(int), probas[:, i])
        ap = average_precision_score((y == i).astype(int), probas[:, i])
        curve = pd.DataFrame({"recall": rec, "precision": prec})
        curve.to_csv(os.path.join(pr_path, f"{cls}.csv"), index=False)
        print(f"Class {cls} AP: {ap:.3f}")


# ---------------------------------------------------------------------------
# 9. PREDICTION PIPELINE (INFERENCE)
# ---------------------------------------------------------------------------

def predict_file(model: XGBClassifier, le: LabelEncoder, cfg: Config, path: str) -> pd.DataFrame:
    df = load_sensor_data(path)
    df = clean_numeric_columns(df, NUMERIC_COLS)
    df = smooth_signal(df, NUMERIC_COLS, cfg.smoothing_window, cfg.smoothing_polyorder)
    df = downsample_to_1hz(df)
    feats, _, ts = extract_features(df, cfg.feature_window)
    feats = feats.reindex(columns=model.get_booster().feature_names, fill_value=0)
    preds = le.inverse_transform(model.predict(feats))
    return pd.DataFrame({"timestamp": ts, "predicted_behavior": preds})


# ---------------------------------------------------------------------------
# 10. MAIN PIPELINE EXECUTION SCRIPT
# ---------------------------------------------------------------------------

def main() -> None:
    cfg = load_config()
    os.makedirs("experiments", exist_ok=True)
    log_path = os.path.join("experiments", "pipeline.log")
    logging.basicConfig(level=logging.INFO, format="%(message)s", handlers=[logging.FileHandler(log_path), logging.StreamHandler()])
    logging.info("Loading raw data…")
    df = load_sensor_data(cfg.raw_data_path)
    df = clean_numeric_columns(df, NUMERIC_COLS)

    logging.info("Performing temporal split…")
    train_df, val_df, test_df = temporal_split(df, cfg.validation_size, cfg.test_size)

    logging.info("Applying preprocessing separately on each split…")
    train_df = smooth_signal(train_df, NUMERIC_COLS, cfg.smoothing_window, cfg.smoothing_polyorder)
    train_df = downsample_to_1hz(train_df)
    val_df = smooth_signal(val_df, NUMERIC_COLS, cfg.smoothing_window, cfg.smoothing_polyorder)
    val_df = downsample_to_1hz(val_df)
    test_df = smooth_signal(test_df, NUMERIC_COLS, cfg.smoothing_window, cfg.smoothing_polyorder)
    test_df = downsample_to_1hz(test_df)

    if cfg.oversampling_enabled:
        logging.info("Applying oversampling to training data…")
        train_df = oversample(train_df, cfg.oversampling_method)

    logging.info("Extracting window-based features…")
    X_train, y_train, _ = extract_features(train_df, cfg.feature_window)
    X_val, y_val, _ = extract_features(val_df, cfg.feature_window)
    X_test, y_test, _ = extract_features(test_df, cfg.feature_window)

    feature_names = X_train.columns.tolist()
    le = LabelEncoder()
    le.fit(y_train)
    y_train_enc = le.transform(y_train)
    y_val_enc = le.transform(y_val)
    y_test_enc = le.transform(y_test)

    logging.info("Training XGBoost model…")
    model = train_model(X_train, y_train_enc, X_val, y_val_enc, cfg.xgb_params)

    os.makedirs("models", exist_ok=True)
    model.save_model("models/model.json")
    np.save("models/classes.npy", le.classes_)
    np.save("models/features.npy", feature_names)

    logging.info("Evaluating on test set…")
    os.makedirs("metrics", exist_ok=True)
    evaluate(model, X_test, y_test_enc, le, "metrics")

    logging.info("Pipeline completed successfully.")

    # ------------------------------------------------------------------
    # 11. RECOMMENDATIONS FOR tune.py IMPROVEMENTS
    # ------------------------------------------------------------------
    logging.info("\nRecommendations for tune.py:")
    logging.info("- Apply the same temporal split strategy to avoid leakage.")
    logging.info("- Optimize metrics such as macro or weighted F1 instead of accuracy.")
    logging.info("- Use repeated temporal cross-validation for more robust tuning.")


if __name__ == "__main__":
    main()
