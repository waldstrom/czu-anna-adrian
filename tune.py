import os
import shutil
import logging
import subprocess

import optuna
import yaml
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier

from helpers.utils import (
    create_experiment_folder,
    load_sensor_data,
    smooth_signal,
    downsample_to_1hz_median,
    extract_features,
    oversample_minority,
)


COLUMNS = ["Acc_x sm", "Acc_y sm", "Acc_z sm", "Mag_x", "Mag_y", "Mag_z", "VeDBA"]


def setup_logger(path: str) -> logging.Logger:
    logger = logging.getLogger("tune")
    logger.setLevel(logging.INFO)
    fh = logging.FileHandler(path, mode="w")
    ch = logging.StreamHandler()
    for h in (fh, ch):
        h.setFormatter(logging.Formatter("%(message)s"))
    logger.handlers = [fh, ch]
    return logger


def main() -> None:
    with open("config.yaml") as f:
        all_cfg = yaml.safe_load(f)
    train_cfg = all_cfg["train"]
    tune_cfg = all_cfg.get("tune", {})

    exp_dir = create_experiment_folder(train_cfg["experiment_base_dir"])
    shutil.copy("config.yaml", os.path.join(exp_dir, "config.yaml"))

    logger = setup_logger(os.path.join(exp_dir, "logs", "tune_log.txt"))
    log = logger.info

    log("Loading and preparing data for tuning...")
    df = load_sensor_data(train_cfg["train_data_path"], date_format="%d/%m/%Y")
    df = smooth_signal(df, COLUMNS, train_cfg["smoothing_window"], train_cfg["smoothing_polyorder"])
    df = downsample_to_1hz_median(df)

    X, y, _ = extract_features(df, train_cfg["feature_window"])
    le = LabelEncoder()
    y = le.fit_transform(y)

    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    os_cfg = train_cfg.get("oversampling", {})
    X_train, y_train = oversample_minority(
        X_train,
        y_train,
        enabled=os_cfg.get("enabled", True),
        strategy=os_cfg.get("mode", "strict"),
        ratio=os_cfg.get("moderate_ratio", 1.0),
    )

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 2000),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "gamma": trial.suggest_float("gamma", 0, 5),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "reg_alpha": trial.suggest_float("reg_alpha", 0, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0, 5.0),
            "random_state": 42,
            "n_jobs": -1,
        }
        model = XGBClassifier(**params)
        model.fit(X_train, y_train)
        preds = model.predict(X_valid)
        return accuracy_score(y_valid, preds)

    storage_path = os.path.join(exp_dir, "optuna.db")
    study = optuna.create_study(
        direction=tune_cfg.get("direction", "maximize"),
        study_name="xgb_tuning",
        storage=f"sqlite:///{storage_path}",
    )
    study.optimize(objective, n_trials=tune_cfg.get("n_trials", 20))

    with open(os.path.join(exp_dir, "best_params.yaml"), "w") as f:
        yaml.safe_dump(study.best_params, f)
    log(f"Best params: {study.best_params}")
    log(f"Study database stored at {storage_path}")

    port = str(tune_cfg.get("port", 8080))
    try:
        subprocess.Popen([
            "optuna-dashboard",
            f"sqlite:///{storage_path}",
            "--port",
            port,
            "--quiet",
        ])
        log(f"Optuna dashboard running on http://localhost:{port}")
    except FileNotFoundError:
        log("optuna-dashboard command not found. Install optuna-dashboard to use the web UI.")


if __name__ == "__main__":
    main()
