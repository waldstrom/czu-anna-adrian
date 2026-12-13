# MIT License — Copyright (c) 2026 Adrian F. Meyer
#
# Released under the MIT License. Provided "as is", without warranty.
#
# Citation requested:
# Pilská et al. (2026) Machine-Learning Classification of Red Deer Behaviour Using
# Multisensor Biologging: An XGBoost Approach. (in preparation)
"""Hyperparameter tuning for XGBoost training with Optuna."""

import os
import shutil
import logging
import subprocess
import sys

import optuna
import yaml
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from helpers.utils import (
    create_experiment_folder,
    oversample_minority,
)


COLUMNS = ["Acc_x sm", "Acc_y sm", "Acc_z sm", "Mag_x", "Mag_y", "Mag_z", "VeDBA"]
DEFAULT_CONFIG = os.path.join("configs", "config.yaml")


def setup_logger(path: str) -> logging.Logger:
    logger = logging.getLogger("tune")
    logger.setLevel(logging.INFO)
    fh = logging.FileHandler(path, mode="w")
    ch = logging.StreamHandler()
    for h in (fh, ch):
        h.setFormatter(logging.Formatter("%(message)s"))
    logger.handlers = [fh, ch]
    return logger


def main(config_path: str = DEFAULT_CONFIG) -> None:
    from validation_studio.legacy import require_legacy_opt_in
    require_legacy_opt_in()
    with open(config_path) as f:
        all_cfg = yaml.safe_load(f)
    train_cfg = all_cfg["train"]
    tune_cfg = all_cfg.get("tune", {})

    exp_dir = create_experiment_folder(train_cfg["experiment_base_dir"])
    shutil.copy(config_path, os.path.join(exp_dir, "config.yaml"))

    logger = setup_logger(os.path.join(exp_dir, "logs", "tune_log.txt"))
    log = logger.info

    log("Loading and preparing data for tuning...")
    train_df = pd.read_csv(train_cfg["train_data_path"], parse_dates=["timestamp"])
    test_df = pd.read_csv(train_cfg["test_data_path"], parse_dates=["timestamp"])

    X_train = train_df.drop(columns=["behavior", "timestamp"], errors="ignore")
    y_train = train_df["behavior"].tolist()
    X_test = test_df.drop(columns=["behavior", "timestamp"], errors="ignore")
    y_test = test_df["behavior"].tolist()
    le = LabelEncoder()
    le.fit(pd.concat([pd.Series(y_train), pd.Series(y_test)]))
    y_train = le.transform(y_train)
    y_test = le.transform(y_test)

    os_cfg = train_cfg.get("oversampling", {})
    X_train, y_train = oversample_minority(
        X_train,
        y_train,
        enabled=os_cfg.get("enabled", True),
        strategy=os_cfg.get("mode", "strict"),
        ratio=os_cfg.get("moderate_ratio", 1.0),
    )

    search_space = {
        "n_estimators": {"min": 500, "max": 2000},
        "learning_rate": {"min": 0.01, "max": 0.2},
        "max_depth": {"min": 6, "max": 15},
        "subsample": {"min": 0.7, "max": 1.0},
        "colsample_bytree": {"min": 0.6, "max": 1.0},
        "gamma": {"min": 0.0, "max": 5.0},
        "min_child_weight": {"min": 1, "max": 10},
        "reg_alpha": {"min": 0.0, "max": 1.0},
        "reg_lambda": {"min": 0.0, "max": 5.0},
    }
    search_space.update(tune_cfg.get("search_space", {}))

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int(
                "n_estimators",
                search_space["n_estimators"]["min"],
                search_space["n_estimators"]["max"],
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate",
                search_space["learning_rate"]["min"],
                search_space["learning_rate"]["max"],
            ),
            "max_depth": trial.suggest_int(
                "max_depth",
                search_space["max_depth"]["min"],
                search_space["max_depth"]["max"],
            ),
            "subsample": trial.suggest_float(
                "subsample",
                search_space["subsample"]["min"],
                search_space["subsample"]["max"],
            ),
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree",
                search_space["colsample_bytree"]["min"],
                search_space["colsample_bytree"]["max"],
            ),
            "gamma": trial.suggest_float(
                "gamma",
                search_space["gamma"]["min"],
                search_space["gamma"]["max"],
            ),
            "min_child_weight": trial.suggest_int(
                "min_child_weight",
                search_space["min_child_weight"]["min"],
                search_space["min_child_weight"]["max"],
            ),
            "reg_alpha": trial.suggest_float(
                "reg_alpha",
                search_space["reg_alpha"]["min"],
                search_space["reg_alpha"]["max"],
            ),
            "reg_lambda": trial.suggest_float(
                "reg_lambda",
                search_space["reg_lambda"]["min"],
                search_space["reg_lambda"]["max"],
            ),
            "random_state": 42,
            "n_jobs": -1,
        }
        model = XGBClassifier(**params)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        return accuracy_score(y_test, preds)

    storage_path = os.path.join(exp_dir, "optuna.db")
    study = optuna.create_study(
        direction=tune_cfg.get("direction", "maximize"),
        study_name="xgb_tuning",
        storage=f"sqlite:///{storage_path}",
    )

    port = str(tune_cfg.get("port", 8080))
    try:
        subprocess.Popen(
            [
                "optuna-dashboard",
                f"sqlite:///{storage_path}",
                "--port",
                port,
                "--quiet",
            ]
        )
        log(f"Optuna dashboard running on http://localhost:{port}")
    except FileNotFoundError:
        log("optuna-dashboard command not found. Install optuna-dashboard to use the web UI.")

    study.optimize(objective, n_trials=tune_cfg.get("n_trials", 20))

    with open(os.path.join(exp_dir, "best_params.yaml"), "w") as f:
        yaml.safe_dump(study.best_params, f)
    log(f"Best params: {study.best_params}")
    log(f"Study database stored at {storage_path}")


if __name__ == "__main__":
    config_arg = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_CONFIG
    main(config_arg)
    print("🐗 Processing complete! 🦌")

