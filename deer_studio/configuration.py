"""Defaults for the feature extractor and the metadata stored with a fit."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def default_config() -> dict:
    return {"columns": {k: None for k in ["animal_id", "timestamp", "date", "time", "session", "label",
             "acc_x", "acc_y", "acc_z", "mag_x", "mag_y", "mag_z", "supplied_vedba"]},
        "sampling_hz": 10.0, "expected_animals": 7, "input_stage": "preprocessed", "other_policy": "keep",
        "timestamp_format": None, "timestamp_policy": "exact", "animal_id_policy": "literal",
        "unlabelled_policy": "legacy", "label_pooling": "off",
        "training": {"rare_phase_augmentation": False, "class_weight": "off"},
        "features": {"window_seconds": 1.0, "stride_seconds": 1.0, "target_hz": 10.0,
             "smoothing_samples": 5, "smoothing_polyorder": 2, "static_window_seconds": 2.0,
             "feature_set": "combined", "include_pose": False, "include_magnetometer": True,
             "include_vedba": True, "transition_policy": "drop", "multitemporal": "off", "motion": "off", "motion_source": "filtered"},
        "validation": {"strategy": "leave_one_animal_out", "n_splits": 7, "inner_splits": 3,
             "block_seconds": 15.0, "gap_seconds": 3.0, "seed": 42},
        "models": ["xgboost"], "tuning": {"trials": 0, "metric": "macro_f1", "threads": 2},
        "importance": {"enabled": False, "repeats": 5, "max_samples": 1000},
        "uncertainty": {"bootstrap_repeats": 1000}, "deployment": {"fit_final": False}, "metadata": {}}


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value
