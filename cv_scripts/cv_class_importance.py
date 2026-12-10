# MIT License — Copyright (c) 2026 Adrian F. Meyer
#
# Released under the MIT License. Provided "as is", without warranty.
#
# Citation requested:
# Pilská et al. (2026) Machine-Learning Classification of Red Deer Behaviour Using
# Multisensor Biologging: An XGBoost Approach. (in preparation)
"""Compute class-wise feature importance for a specific CV fold."""

from __future__ import annotations

import argparse
import os
import sys
from typing import Tuple

import numpy as np
import pandas as pd
import xgboost as xgb
import yaml
from sklearn.model_selection import train_test_split

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

DEFAULT_CONFIG = os.path.join("configs", "cv_config.yaml")


def _resolve_path(path: str) -> str:
    if os.path.isabs(path):
        return path
    return os.path.abspath(os.path.join(REPO_ROOT, path))


def _load_config(config_path: str) -> tuple[dict, dict]:
    with open(config_path) as f:
        all_cfg = yaml.safe_load(f)
    return all_cfg, all_cfg["cv_train"]


def _load_fold_split(
    features_path: str,
    fold_idx: int,
    test_size: float,
    random_seed: int,
    drop_other: bool,
    subset: str,
) -> pd.DataFrame:
    full_df = pd.read_csv(features_path, parse_dates=["timestamp"])

    if "behavior" not in full_df.columns:
        raise ValueError("Feature dataset must include a 'behavior' column.")

    stratify = full_df["behavior"]
    train_df, test_df = train_test_split(
        full_df,
        test_size=test_size,
        random_state=random_seed + fold_idx,
        stratify=stratify,
    )

    if subset == "train":
        subset_df = train_df.copy()
    elif subset == "test":
        subset_df = test_df.copy()
    elif subset == "all":
        subset_df = pd.concat([train_df, test_df], ignore_index=True)
    else:
        raise ValueError(f"Unsupported subset '{subset}'.")

    if drop_other:
        subset_df["behavior"] = subset_df["behavior"].replace({"Other": pd.NA})
        subset_df = subset_df.dropna(subset=["behavior"])

    return subset_df


def _load_model_assets(fold_dir: str) -> Tuple[xgb.Booster, np.ndarray, np.ndarray]:
    model_path = os.path.join(fold_dir, "models", "xgb_model.json")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Missing model file at {model_path}")

    booster = xgb.Booster()
    booster.load_model(model_path)

    feature_names_path = os.path.join(fold_dir, "models", "feature_names.npy")
    classes_path = os.path.join(fold_dir, "models", "classes.npy")
    if not os.path.exists(feature_names_path):
        raise FileNotFoundError(f"Missing feature names at {feature_names_path}")
    if not os.path.exists(classes_path):
        raise FileNotFoundError(f"Missing classes at {classes_path}")

    feature_names = np.load(feature_names_path, allow_pickle=True)
    classes = np.load(classes_path, allow_pickle=True)
    return booster, feature_names, classes


def _reshape_contribs(contribs: np.ndarray, n_classes: int, n_features: int) -> np.ndarray:
    if contribs.ndim == 3:
        if contribs.shape[1] == n_classes and contribs.shape[2] == n_features + 1:
            return contribs
        if contribs.shape[1] == n_features + 1 and contribs.shape[2] == n_classes:
            return np.transpose(contribs, (0, 2, 1))
        raise ValueError("Unexpected SHAP contribution tensor shape.")
    if contribs.ndim == 2:
        expected = n_classes * (n_features + 1)
        if contribs.shape[1] != expected:
            raise ValueError("Unexpected SHAP contribution array shape.")
        return contribs.reshape(contribs.shape[0], n_classes, n_features + 1)
    raise ValueError("Unexpected SHAP contribution array dimensions.")


def _compute_class_importance(
    booster: xgb.Booster,
    features: pd.DataFrame,
    feature_names: np.ndarray,
    classes: np.ndarray,
) -> pd.DataFrame:
    features = features.reindex(columns=list(feature_names), fill_value=0)
    dmatrix = xgb.DMatrix(features, feature_names=list(feature_names))
    contribs = booster.predict(dmatrix, pred_contribs=True)
    contribs = _reshape_contribs(contribs, len(classes), len(feature_names))

    records = []
    for class_idx, class_name in enumerate(classes):
        class_contribs = contribs[:, class_idx, :-1]
        mean_abs = np.mean(np.abs(class_contribs), axis=0)
        for feat, value in zip(feature_names, mean_abs):
            records.append(
                {
                    "class": class_name,
                    "feature": feat,
                    "mean_abs_shap": value,
                }
            )
    return pd.DataFrame(records)


def main() -> None:
    from validation_studio.legacy import require_legacy_opt_in
    require_legacy_opt_in()
    parser = argparse.ArgumentParser(
        description="Compute class-wise SHAP feature importance for a CV fold."
    )
    parser.add_argument(
        "--run-dir",
        required=True,
        help="Path to the CV run directory (e.g., experiments_cv/cv_run_...).",
    )
    parser.add_argument("--fold", type=int, required=True, help="Fold index (1-based).")
    parser.add_argument(
        "--config",
        default=None,
        help="Path to cv_config.yaml (defaults to run-dir/cv_config.yaml).",
    )
    parser.add_argument(
        "--subset",
        choices=["train", "test", "all"],
        default="test",
        help="Which subset to compute importance on.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap on number of rows used to compute importance.",
    )
    args = parser.parse_args()

    run_dir = _resolve_path(args.run_dir)
    fold_dir = os.path.join(run_dir, f"fold_{args.fold:02d}")
    if not os.path.isdir(fold_dir):
        raise FileNotFoundError(f"Fold directory not found: {fold_dir}")

    config_path = args.config or os.path.join(run_dir, "cv_config.yaml")
    config_path = _resolve_path(config_path)
    all_cfg, cfg = _load_config(config_path)

    features_path = _resolve_path(cfg["features_path"])
    test_size = cfg.get("test_size", 0.2)
    random_seed = cfg.get("random_seed", 42)
    drop_other = all_cfg.get("replace_other_with_na", False)

    subset_df = _load_fold_split(
        features_path=features_path,
        fold_idx=args.fold,
        test_size=test_size,
        random_seed=random_seed,
        drop_other=drop_other,
        subset=args.subset,
    )

    if args.max_samples is not None and len(subset_df) > args.max_samples:
        subset_df = subset_df.sample(n=args.max_samples, random_state=42)

    features = subset_df.drop(columns=["behavior", "timestamp"], errors="ignore")

    booster, feature_names, classes = _load_model_assets(fold_dir)
    importance_df = _compute_class_importance(
        booster=booster,
        features=features,
        feature_names=feature_names,
        classes=classes,
    )

    metrics_dir = os.path.join(fold_dir, "metrics")
    os.makedirs(metrics_dir, exist_ok=True)
    out_path = os.path.join(
        metrics_dir, f"class_feature_importance_{args.subset}.csv"
    )
    importance_df.to_csv(out_path, index=False)
    print(f"✅ Saved class-wise feature importance to {out_path}")

    for class_name in classes:
        class_df = importance_df[importance_df["class"] == class_name]
        safe_name = str(class_name).replace(" ", "_")
        class_path = os.path.join(
            metrics_dir, f"class_feature_importance_{args.subset}_{safe_name}.csv"
        )
        class_df.to_csv(class_path, index=False)
    print(f"📊 Wrote per-class CSVs to {metrics_dir}")


if __name__ == "__main__":
    main()

