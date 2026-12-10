# MIT License — Copyright (c) 2026 Adrian F. Meyer
#
# Released under the MIT License. Provided "as is", without warranty.
#
# Citation requested:
# Pilská et al. (2026) Machine-Learning Classification of Red Deer Behaviour Using
# Multisensor Biologging: An XGBoost Approach. (in preparation)
"""Advanced cross-validation evaluation utilities."""

from __future__ import annotations

import argparse
import importlib.util
import logging
import os
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Iterable

import joblib
import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from scipy.stats import ttest_rel
from sklearn.calibration import calibration_curve
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.inspection import PartialDependenceDisplay
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_curve,
)
from sklearn.model_selection import learning_curve, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted
from statsmodels.stats.contingency_tables import mcnemar
from xgboost import XGBClassifier

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from helpers.utils import oversample_minority


@dataclass
class EvalConfig:
    n_permutation_repeats: int = 30
    permutation_scoring: str = "f1_macro"
    permutation_top_n: int = 12
    permutation_max_samples: int | None = 5000
    bayes_bootstrap_samples: int = 2000
    overlap_min_samples: int = 30
    learning_curve_train_sizes: tuple[float, ...] = (0.1, 0.3, 0.5, 0.7, 1.0)
    learning_curve_cv: int = 3
    learning_curve_scoring: str = "f1_macro"
    learning_curve_max_samples: int | None = 5000
    oversampling_ratios: tuple[float, ...] = (0.5, 1.0, 1.5)
    oversampling_enabled: bool = True
    calibration_bins: int = 10
    transition_window: int = 1
    temporal_window_days: int = 7
    temporal_min_samples: int = 30
    shap_sample_size: int = 1000
    hyperparam_learning_rates: tuple[float, ...] = (0.05, 0.1, 0.2)
    hyperparam_max_depths: tuple[int, ...] = (4, 6, 8)
    compare_random_forest: bool = False
    random_forest_params: dict = field(default_factory=dict)


def setup_logger(log_path: str) -> logging.Logger:
    logger = logging.getLogger(log_path)
    logger.setLevel(logging.INFO)
    fh = logging.FileHandler(log_path, mode="w")
    ch = logging.StreamHandler(sys.stdout)
    for handler in (fh, ch):
        handler.setFormatter(logging.Formatter("%(message)s"))
    logger.handlers = [fh, ch]
    return logger


def _load_eval_config(cfg: dict) -> EvalConfig:
    eval_cfg = cfg.get("cv_evaluation", {})
    return EvalConfig(
        n_permutation_repeats=eval_cfg.get("n_permutation_repeats", 30),
        permutation_scoring=eval_cfg.get("permutation_scoring", "f1_macro"),
        permutation_top_n=eval_cfg.get("permutation_top_n", 12),
        permutation_max_samples=eval_cfg.get("permutation_max_samples", 5000),
        bayes_bootstrap_samples=eval_cfg.get("bayes_bootstrap_samples", 2000),
        overlap_min_samples=eval_cfg.get("overlap_min_samples", 30),
        learning_curve_train_sizes=tuple(eval_cfg.get("learning_curve_train_sizes", (0.1, 0.3, 0.5, 0.7, 1.0))),
        learning_curve_cv=eval_cfg.get("learning_curve_cv", 3),
        learning_curve_scoring=eval_cfg.get("learning_curve_scoring", "f1_macro"),
        learning_curve_max_samples=eval_cfg.get("learning_curve_max_samples", 5000),
        oversampling_ratios=tuple(eval_cfg.get("oversampling_ratios", (0.5, 1.0, 1.5))),
        oversampling_enabled=eval_cfg.get("oversampling_enabled", True),
        calibration_bins=eval_cfg.get("calibration_bins", 10),
        transition_window=eval_cfg.get("transition_window", 1),
        temporal_window_days=eval_cfg.get("temporal_window_days", 7),
        temporal_min_samples=eval_cfg.get("temporal_min_samples", 30),
        shap_sample_size=eval_cfg.get("shap_sample_size", 1000),
        hyperparam_learning_rates=tuple(eval_cfg.get("hyperparam_learning_rates", (0.05, 0.1, 0.2))),
        hyperparam_max_depths=tuple(eval_cfg.get("hyperparam_max_depths", (4, 6, 8))),
        compare_random_forest=eval_cfg.get("compare_random_forest", False),
        random_forest_params=eval_cfg.get("random_forest_params", {}),
    )


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _sample_permutation_data(
    X: pd.DataFrame,
    y: np.ndarray,
    max_samples: int | None,
    log,
) -> tuple[pd.DataFrame, np.ndarray]:
    if max_samples is None or len(X) <= max_samples:
        return X, y

    sample_size = min(max_samples, len(X))
    y = np.asarray(y)

    try:
        X_sample, _, y_sample, _ = train_test_split(
            X,
            y,
            train_size=sample_size,
            stratify=y,
            random_state=42,
        )
        log(
            "Permutation importance sampling: "
            f"using {sample_size} stratified rows out of {len(X)}."
        )
        return X_sample, y_sample
    except ValueError as exc:
        log(
            "Permutation importance sampling: "
            f"stratified sampling failed ({exc}); using random subset."
        )
        rng = np.random.default_rng(42)
        indices = rng.choice(len(X), size=sample_size, replace=False)
        return X.iloc[indices], y[indices]


def _bayesian_bootstrap_metric(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn,
    samples: int,
) -> tuple[float, float, float]:
    n = len(y_true)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    weights = np.random.default_rng(42).dirichlet(np.ones(n), size=samples)
    values = []
    for w in weights:
        values.append(metric_fn(y_true, y_pred, sample_weight=w))
    values = np.asarray(values)
    return np.nanmean(values), np.nanpercentile(values, 2.5), np.nanpercentile(values, 97.5)


def _plot_chord_diagram(cm: np.ndarray, labels: list[str], path: str) -> None:
    total = cm.sum()
    if total == 0:
        return
    n = len(labels)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    coords = np.column_stack((np.cos(angles), np.sin(angles)))

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={"aspect": "equal"})
    ax.set_axis_off()
    max_offdiag = np.max(cm - np.diag(np.diag(cm))) if n > 1 else 0
    for i in range(n):
        ax.text(
            1.1 * coords[i, 0],
            1.1 * coords[i, 1],
            labels[i],
            ha="center",
            va="center",
        )

    for i in range(n):
        for j in range(n):
            if i == j or cm[i, j] == 0:
                continue
            lw = 0.5 + 4 * (cm[i, j] / max_offdiag) if max_offdiag > 0 else 0.5
            ax.plot(
                [coords[i, 0], coords[j, 0]],
                [coords[i, 1], coords[j, 1]],
                linewidth=lw,
                alpha=0.6,
            )
    fig.suptitle("Misclassification Chord Diagram")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_radar(class_metrics: pd.DataFrame, path: str) -> None:
    metrics = ["precision", "recall", "f1"]
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={"polar": True})
    for _, row in class_metrics.iterrows():
        values = [row[m] for m in metrics]
        values += values[:1]
        ax.plot(angles, values, label=row["class"])
        ax.fill(angles, values, alpha=0.1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([m.capitalize() for m in metrics])
    ax.set_ylim(0, 1)
    ax.set_title("Class-wise Performance Radar")
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_prg_curves(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    classes: list[str],
    path: str,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    for idx, cls in enumerate(classes):
        y_bin = (y_true == idx).astype(int)
        precision, recall, _ = precision_recall_curve(y_bin, y_proba[:, idx])
        prevalence = y_bin.mean()
        if prevalence == 0 or prevalence == 1:
            continue
        denom = 1 - prevalence
        precision_gain = (precision - prevalence) / denom
        recall_gain = (recall - prevalence) / denom
        ax.plot(recall_gain, precision_gain, label=cls)
    ax.axhline(0, color="black", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Recall Gain")
    ax.set_ylabel("Precision Gain")
    ax.set_title("Precision-Recall Gain Curves")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _save_rf_fold_outputs(
    rf_model: RandomForestClassifier,
    rf_pred: np.ndarray,
    rf_proba: np.ndarray,
    y_true: np.ndarray,
    y_true_labels: np.ndarray,
    classes: list[str],
    fold_dir: str,
    fold_idx: int,
    rf_metrics: dict,
    rf_params: dict,
) -> None:
    rf_dir = os.path.join(fold_dir, "rf_baseline")
    metrics_dir = os.path.join(rf_dir, "metrics")
    models_dir = os.path.join(rf_dir, "models")
    preds_dir = os.path.join(rf_dir, "predictions")
    _ensure_dir(metrics_dir)
    _ensure_dir(models_dir)
    _ensure_dir(preds_dir)

    joblib.dump(rf_model, os.path.join(models_dir, "random_forest.joblib"))
    with open(os.path.join(models_dir, "random_forest_params.yaml"), "w") as f:
        yaml.safe_dump(rf_params, f, sort_keys=False)

    summary_row = {"fold": fold_idx, **rf_metrics}
    pd.DataFrame([summary_row]).to_csv(
        os.path.join(metrics_dir, "summary.csv"), index=False
    )

    cm = confusion_matrix(y_true, rf_pred, labels=range(len(classes)))
    cm_df = pd.DataFrame(cm, index=classes, columns=classes)
    cm_df.to_csv(os.path.join(metrics_dir, "confusion_matrix.csv"))

    class_rows = []
    for cls_idx, cls in enumerate(classes):
        class_rows.append(
            {
                "class": cls,
                "precision": precision_score(
                    y_true == cls_idx,
                    rf_pred == cls_idx,
                    zero_division=0,
                ),
                "recall": recall_score(
                    y_true == cls_idx,
                    rf_pred == cls_idx,
                    zero_division=0,
                ),
                "f1": f1_score(
                    y_true == cls_idx,
                    rf_pred == cls_idx,
                    zero_division=0,
                ),
            }
        )
    pd.DataFrame(class_rows).to_csv(
        os.path.join(metrics_dir, "class_metrics.csv"), index=False
    )

    pred_labels = np.array([classes[idx] for idx in rf_pred])
    preds_df = pd.DataFrame(
        {
            "true_label": y_true_labels,
            "predicted_label": pred_labels,
        }
    )
    proba_df = pd.DataFrame(
        rf_proba,
        columns=[f"proba_{cls}" for cls in classes],
    )
    pd.concat([preds_df, proba_df], axis=1).to_csv(
        os.path.join(preds_dir, "predictions.csv"), index=False
    )


def _plot_violin_predictions(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    classes: list[str],
    path: str,
) -> None:
    data = []
    for idx in range(len(classes)):
        data.append(y_proba[y_true == idx, idx])
    fig, ax = plt.subplots(figsize=(10, 6))
    parts = ax.violinplot(data, showmeans=False, showmedians=True)
    for body in parts["bodies"]:
        body.set_alpha(0.5)
    for i, dist in enumerate(data, start=1):
        if dist.size == 0:
            continue
        jitter = np.random.default_rng(42).normal(0, 0.03, size=dist.size)
        ax.scatter(np.full_like(dist, i) + jitter, dist, s=10, alpha=0.4)
    ax.set_xticks(range(1, len(classes) + 1))
    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_ylabel("Predicted Probability for True Class")
    ax.set_title("Prediction Confidence per Class")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_metric_heatmap(metric_df: pd.DataFrame, path: str) -> None:
    corr = metric_df.corr()
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticklabels(corr.columns)
    for i in range(len(corr.columns)):
        for j in range(len(corr.columns)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center")
    fig.colorbar(im, ax=ax)
    ax.set_title("Fold Metric Correlations")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_transition_matrix(matrix: pd.DataFrame, path: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(matrix.columns)))
    ax.set_yticks(range(len(matrix.index)))
    ax.set_xticklabels(matrix.columns, rotation=45, ha="right")
    ax.set_yticklabels(matrix.index)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, int(matrix.iloc[i, j]), ha="center", va="center")
    fig.colorbar(im, ax=ax)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_decision_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    classes: list[str],
    path: str,
) -> None:
    thresholds = np.linspace(0.01, 0.99, 50)
    fig, ax = plt.subplots(figsize=(8, 6))
    n = len(y_true)
    for idx, cls in enumerate(classes):
        y_bin = (y_true == idx).astype(int)
        net_benefits = []
        for thr in thresholds:
            pred = (y_proba[:, idx] >= thr).astype(int)
            tp = np.sum((pred == 1) & (y_bin == 1))
            fp = np.sum((pred == 1) & (y_bin == 0))
            nb = (tp / n) - (fp / n) * (thr / (1 - thr))
            net_benefits.append(nb)
        ax.plot(thresholds, net_benefits, label=cls)
    ax.axhline(0, color="black", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Net Benefit")
    ax.set_title("Decision Curve Analysis")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _cost_sensitive_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: list[str],
    cost_matrix: pd.DataFrame,
) -> float:
    label_to_idx = {cls: idx for idx, cls in enumerate(classes)}
    total_cost = 0.0
    for true, pred in zip(y_true, y_pred):
        total_cost += cost_matrix.iloc[label_to_idx[classes[true]], label_to_idx[classes[pred]]]
    return total_cost / len(y_true) if len(y_true) else float("nan")


def _temporal_windows(df: pd.DataFrame, window_days: int) -> Iterable[pd.DataFrame]:
    if df.empty:
        return []
    start = df["timestamp"].min()
    end = df["timestamp"].max()
    window = timedelta(days=window_days)
    current = start
    while current <= end:
        mask = (df["timestamp"] >= current) & (df["timestamp"] < current + window)
        subset = df.loc[mask]
        if not subset.empty:
            yield subset
        current += window


def _encode_labels(labels: Iterable[str], label_to_idx: dict[str, int]) -> np.ndarray:
    return np.array([label_to_idx[label] for label in labels])


class LabelEncodedXGBClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, xgb_params: dict) -> None:
        self.xgb_params = xgb_params

    def fit(self, X: pd.DataFrame, y: Iterable[str]) -> "LabelEncodedXGBClassifier":
        self.label_encoder_ = LabelEncoder()
        y_encoded = self.label_encoder_.fit_transform(y)
        params = dict(self.xgb_params)
        if "num_class" in params:
            params["num_class"] = len(self.label_encoder_.classes_)
        self.model_ = XGBClassifier(**params)
        self.model_.fit(X, y_encoded)
        self.classes_ = self.label_encoder_.classes_
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        check_is_fitted(self, "model_")
        preds = self.model_.predict(X)
        return self.label_encoder_.inverse_transform(preds.astype(int))

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        check_is_fitted(self, "model_")
        return self.model_.predict_proba(X)


def _fit_xgb_with_label_encoder(
    X: pd.DataFrame,
    y: Iterable[str],
    xgb_params: dict,
) -> XGBClassifier:
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    params = dict(xgb_params)
    if "num_class" in params:
        params["num_class"] = len(label_encoder.classes_)
    model = XGBClassifier(**params)
    model.fit(X, y_encoded)
    return model


def _format_duration(seconds: float) -> str:
    if seconds < 0 or np.isnan(seconds):
        return "unknown"
    return str(timedelta(seconds=int(seconds)))


@contextmanager
def _timed_step(log, name: str, durations: list[tuple[str, float]] | None = None) -> None:
    log(f"Starting {name}...")
    start = time.monotonic()
    try:
        yield
    finally:
        elapsed = time.monotonic() - start
        log(f"Finished {name} in {_format_duration(elapsed)}.")
        if durations is not None:
            durations.append((name, elapsed))


def _count_csv_rows(
    path: str,
    log,
    total_bytes: int | None,
    log_step_fraction: float = 0.1,
) -> int:
    opener = open
    log_progress = total_bytes is not None
    if path.endswith(".gz"):
        import gzip

        opener = gzip.open
        log_progress = False

    rows = 0
    bytes_read = 0
    next_log_fraction = log_step_fraction
    with opener(path, "rb") as handle:
        while True:
            chunk = handle.read(8 * 1024 * 1024)
            if not chunk:
                break
            rows += chunk.count(b"\n")
            bytes_read += len(chunk)
            if log_progress and total_bytes > 0:
                fraction = bytes_read / total_bytes
                if fraction >= next_log_fraction:
                    log(f"Row count progress: {fraction:.0%}")
                    next_log_fraction += log_step_fraction
    if rows > 0:
        rows -= 1
    return max(rows, 0)


def _load_features_dataset(
    features_path: str,
    log,
    chunksize: int = 200_000,
) -> pd.DataFrame:
    total_bytes = None
    if not features_path.endswith(".gz"):
        try:
            total_bytes = os.path.getsize(features_path)
        except OSError:
            total_bytes = None

    total_rows = None
    log("Estimating row count for ETA...")
    count_start = time.monotonic()
    try:
        total_rows = _count_csv_rows(features_path, log, total_bytes)
        count_elapsed = time.monotonic() - count_start
        if total_rows:
            log(f"Row count estimate: {total_rows:,} rows in {_format_duration(count_elapsed)}.")
        else:
            log(f"Row count estimate complete in {_format_duration(count_elapsed)}.")
    except OSError as exc:
        log(f"Row count skipped due to read error: {exc}.")
        total_rows = None

    load_start = time.monotonic()
    if total_rows:
        log(f"Loading dataset (estimated {total_rows:,} rows)...")
    else:
        log("Loading dataset...")

    reader = pd.read_csv(features_path, parse_dates=["timestamp"], chunksize=chunksize)
    frames = []
    loaded_rows = 0
    next_log_fraction = 0.1
    for chunk in reader:
        frames.append(chunk)
        loaded_rows += len(chunk)
        if total_rows and total_rows > 0:
            fraction = loaded_rows / total_rows
            if fraction >= next_log_fraction:
                elapsed = time.monotonic() - load_start
                rate = loaded_rows / elapsed if elapsed > 0 else 0
                remaining = max(total_rows - loaded_rows, 0)
                eta_seconds = remaining / rate if rate > 0 else float("nan")
                log(
                    "Loaded "
                    f"{loaded_rows:,}/{total_rows:,} rows ({fraction:.0%}) - "
                    f"elapsed {_format_duration(elapsed)}, "
                    f"ETA {_format_duration(eta_seconds)}."
                )
                next_log_fraction += 0.1

    full_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    load_elapsed = time.monotonic() - load_start
    log(
        f"Finished loading dataset: {len(full_df):,} rows in {_format_duration(load_elapsed)}."
    )
    return full_df


def main() -> None:
    from validation_studio.legacy import require_legacy_opt_in
    require_legacy_opt_in()
    parser = argparse.ArgumentParser(description="Advanced CV evaluation")
    parser.add_argument("--run-dir", required=True, help="Path to cv_run_* directory")
    parser.add_argument("--config", default=None, help="Optional path to cv_config.yaml")
    args = parser.parse_args()

    run_dir = args.run_dir
    config_path = args.config or os.path.join(run_dir, "cv_config.yaml")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config not found at {config_path}")

    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    eval_cfg = _load_eval_config(cfg)

    cv_cfg = cfg["cv_train"]
    features_path = cv_cfg["features_path"]
    num_folds = cv_cfg.get("num_folds", 25)
    test_size = cv_cfg.get("test_size", 0.2)
    random_seed = cv_cfg.get("random_seed", 42)
    drop_other = cfg.get("replace_other_with_na", False)

    eval_dir = os.path.join(run_dir, "cv_evaluation")
    _ensure_dir(eval_dir)
    _ensure_dir(os.path.join(eval_dir, "plots"))
    _ensure_dir(os.path.join(eval_dir, "metrics"))
    log = setup_logger(os.path.join(eval_dir, "evaluation_log.txt")).info

    step_durations: list[tuple[str, float]] = []
    full_df = _load_features_dataset(features_path, log)
    if drop_other:
        full_df = full_df.copy()
        full_df["behavior"] = full_df["behavior"].replace({"Other": pd.NA})
        full_df = full_df.dropna(subset=["behavior"])

    if "behavior" not in full_df.columns:
        raise ValueError("Features dataset must include a 'behavior' column.")

    stratify = full_df["behavior"]
    fold_metrics = []
    rf_fold_metrics = []
    class_rows = []
    confusion_sum = None
    all_test_records = []
    all_probas = []
    all_true = []
    all_preds = []
    all_timestamps = []
    all_classes: list[str] | None = None

    with _timed_step(log, "cross-validation fold evaluation", step_durations):
        for fold_idx in range(1, num_folds + 1):
            fold_dir = os.path.join(run_dir, f"fold_{fold_idx:02d}")
            model_path = os.path.join(fold_dir, "models", "xgb_model.json")
            classes_path = os.path.join(fold_dir, "models", "classes.npy")
            feature_path = os.path.join(fold_dir, "models", "feature_names.npy")
            if not os.path.exists(model_path):
                log(f"Skipping fold {fold_idx:02d}: model not found.")
                continue

            with _timed_step(log, f"fold {fold_idx:02d} evaluation", step_durations):
                train_df, test_df = train_test_split(
                    full_df,
                    test_size=test_size,
                    random_state=random_seed + fold_idx,
                    stratify=stratify,
                )

                model = XGBClassifier()
                model.load_model(model_path)
                classes = np.load(classes_path, allow_pickle=True).tolist()
                label_to_idx = {cls: idx for idx, cls in enumerate(classes)}
                feature_names = np.load(feature_path).tolist()
                all_classes = classes

                X_train = train_df.drop(columns=["behavior", "timestamp"], errors="ignore")
                X_train = X_train.reindex(columns=feature_names, fill_value=0)
                X_test = test_df.drop(columns=["behavior", "timestamp"], errors="ignore")
                X_test = X_test.reindex(columns=feature_names, fill_value=0)
                y_test = test_df["behavior"].to_numpy()
                y_true = _encode_labels(y_test, label_to_idx)

                y_pred = model.predict(X_test)
                y_proba = model.predict_proba(X_test)

                acc = accuracy_score(y_true, y_pred)
                f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
                precision_macro = precision_score(
                    y_true, y_pred, average="macro", zero_division=0
                )
                recall_macro = recall_score(
                    y_true, y_pred, average="macro", zero_division=0
                )
                mcc = matthews_corrcoef(y_true, y_pred)

                fold_metrics.append(
                    {
                        "fold": fold_idx,
                        "accuracy": acc,
                        "f1_macro": f1_macro,
                        "precision_macro": precision_macro,
                        "recall_macro": recall_macro,
                        "mcc": mcc,
                    }
                )

                cm = confusion_matrix(y_true, y_pred, labels=range(len(classes)))
                confusion_sum = cm if confusion_sum is None else confusion_sum + cm

                for cls_idx, cls in enumerate(classes):
                    class_rows.append(
                        {
                            "fold": fold_idx,
                            "class": cls,
                            "precision": precision_score(
                                y_true == cls_idx,
                                y_pred == cls_idx,
                                zero_division=0,
                            ),
                            "recall": recall_score(
                                y_true == cls_idx,
                                y_pred == cls_idx,
                                zero_division=0,
                            ),
                            "f1": f1_score(
                                y_true == cls_idx,
                                y_pred == cls_idx,
                                zero_division=0,
                            ),
                        }
                    )

                all_test_records.append(test_df.assign(predicted=y_pred))
                all_probas.append(y_proba)
                all_true.append(y_true)
                all_preds.append(y_pred)
                all_timestamps.append(test_df["timestamp"].to_numpy())

                with _timed_step(
                    log,
                    f"fold {fold_idx:02d} permutation importance",
                    step_durations,
                ):
                    X_perm, y_perm = _sample_permutation_data(
                        X_test,
                        y_true,
                        eval_cfg.permutation_max_samples,
                        log,
                    )
                    perm = permutation_importance(
                        model,
                        X_perm,
                        y_perm,
                        n_repeats=eval_cfg.n_permutation_repeats,
                        random_state=42,
                        scoring=eval_cfg.permutation_scoring,
                    )
                    perm_df = pd.DataFrame(
                        {
                            "feature": feature_names,
                            "importance_mean": perm.importances_mean,
                            "importance_std": perm.importances_std,
                        }
                    ).sort_values("importance_mean", ascending=False)
                    perm_df.to_csv(
                        os.path.join(eval_dir, "metrics", f"fold_{fold_idx:02d}_permutation.csv"),
                        index=False,
                    )

                if eval_cfg.compare_random_forest:
                    with _timed_step(
                        log,
                        f"fold {fold_idx:02d} random forest comparison",
                        step_durations,
                    ):
                        rf_params = dict(eval_cfg.random_forest_params)
                        rf_model = RandomForestClassifier(**rf_params)
                        y_train = _encode_labels(train_df["behavior"], label_to_idx)
                        rf_model.fit(X_train, y_train)
                        rf_pred = rf_model.predict(X_test)
                        rf_proba = rf_model.predict_proba(X_test)
                        rf_acc = accuracy_score(y_true, rf_pred)
                        rf_f1_macro = f1_score(
                            y_true, rf_pred, average="macro", zero_division=0
                        )
                        rf_precision_macro = precision_score(
                            y_true, rf_pred, average="macro", zero_division=0
                        )
                        rf_recall_macro = recall_score(
                            y_true, rf_pred, average="macro", zero_division=0
                        )
                        rf_mcc = matthews_corrcoef(y_true, rf_pred)
                        log(
                            "RF vs XGB fold "
                            f"{fold_idx:02d}: "
                            f"acc delta {rf_acc - acc:+.3f}, "
                            f"f1_macro delta {rf_f1_macro - f1_macro:+.3f}, "
                            f"precision_macro delta {rf_precision_macro - precision_macro:+.3f}, "
                            f"recall_macro delta {rf_recall_macro - recall_macro:+.3f}, "
                            f"mcc delta {rf_mcc - mcc:+.3f}"
                        )
                        rf_metrics = {
                            "accuracy": rf_acc,
                            "f1_macro": rf_f1_macro,
                            "precision_macro": rf_precision_macro,
                            "recall_macro": rf_recall_macro,
                            "mcc": rf_mcc,
                        }
                        _save_rf_fold_outputs(
                            rf_model=rf_model,
                            rf_pred=rf_pred,
                            rf_proba=rf_proba,
                            y_true=y_true,
                            y_true_labels=y_test,
                            classes=classes,
                            fold_dir=fold_dir,
                            fold_idx=fold_idx,
                            rf_metrics=rf_metrics,
                            rf_params=rf_params,
                        )
                        rf_fold_metrics.append(
                            {
                                "fold": fold_idx,
                                **rf_metrics,
                            }
                        )

    if not fold_metrics or all_classes is None:
        log("No folds were processed. Exiting.")
        return

    classes = all_classes
    label_to_idx = {cls: idx for idx, cls in enumerate(classes)}
    metrics_df = pd.DataFrame(fold_metrics)
    metrics_df.to_csv(os.path.join(eval_dir, "metrics", "fold_metrics.csv"), index=False)

    if rf_fold_metrics:
        with _timed_step(log, "random forest comparison summary", step_durations):
            rf_metrics_df = pd.DataFrame(rf_fold_metrics)
            rf_metrics_df.to_csv(
                os.path.join(eval_dir, "metrics", "random_forest_fold_metrics.csv"), index=False
            )
            compare_df = metrics_df.merge(
                rf_metrics_df,
                on="fold",
                suffixes=("_xgb", "_rf"),
            )
            sig_rows = []
            for metric in ["accuracy", "f1_macro", "mcc"]:
                xgb_vals = compare_df[f"{metric}_xgb"].to_numpy()
                rf_vals = compare_df[f"{metric}_rf"].to_numpy()
                if len(xgb_vals) < 2:
                    continue
                stat, pval = ttest_rel(xgb_vals, rf_vals)
                sig_rows.append(
                    {
                        "metric": metric,
                        "t_stat": stat,
                        "p_value": pval,
                        "mean_diff_xgb_minus_rf": np.mean(xgb_vals - rf_vals),
                        "n_folds": len(xgb_vals),
                    }
                )
            if sig_rows:
                pd.DataFrame(sig_rows).to_csv(
                    os.path.join(eval_dir, "metrics", "model_significance.csv"),
                    index=False,
                )
            else:
                log("Not enough folds for XGBoost vs RandomForest significance tests.")

    class_df = pd.DataFrame(class_rows)
    class_summary = (
        class_df.groupby("class")[["precision", "recall", "f1"]]
        .mean()
        .reset_index()
    )
    class_summary.to_csv(
        os.path.join(eval_dir, "metrics", "class_summary.csv"), index=False
    )

    with _timed_step(log, "bayesian credible intervals", step_durations):
        all_true_arr = np.concatenate(all_true)
        all_pred_arr = np.concatenate(all_preds)
        acc_mean, acc_low, acc_high = _bayesian_bootstrap_metric(
            all_true_arr,
            all_pred_arr,
            accuracy_score,
            eval_cfg.bayes_bootstrap_samples,
        )
        f1_mean, f1_low, f1_high = _bayesian_bootstrap_metric(
            all_true_arr,
            all_pred_arr,
            lambda yt, yp, sample_weight: f1_score(
                yt, yp, average="macro", zero_division=0, sample_weight=sample_weight
            ),
            eval_cfg.bayes_bootstrap_samples,
        )
        bayes_df = pd.DataFrame(
            [
                {
                    "metric": "accuracy",
                    "mean": acc_mean,
                    "ci_low": acc_low,
                    "ci_high": acc_high,
                },
                {
                    "metric": "f1_macro",
                    "mean": f1_mean,
                    "ci_low": f1_low,
                    "ci_high": f1_high,
                },
            ]
        )
        bayes_df.to_csv(
            os.path.join(eval_dir, "metrics", "bayesian_intervals.csv"), index=False
        )

    with _timed_step(log, "fold stability metrics", step_durations):
        stability = []
        for metric in ["accuracy", "f1_macro", "mcc"]:
            values = metrics_df[metric].to_numpy(dtype=float)
            mean = np.nanmean(values)
            std = np.nanstd(values, ddof=1)
            cv_percent = (std / mean * 100) if mean else float("nan")
            stability.append(
                {"metric": metric, "mean": mean, "std": std, "cv_percent": cv_percent}
            )
        stability_df = pd.DataFrame(stability)
        stability_df.to_csv(
            os.path.join(eval_dir, "metrics", "fold_stability.csv"), index=False
        )

    with _timed_step(log, "metric correlation heatmap", step_durations):
        _plot_metric_heatmap(
            metrics_df[["accuracy", "precision_macro", "recall_macro", "f1_macro", "mcc"]],
            os.path.join(eval_dir, "plots", "fold_metric_correlations.png"),
        )

    with _timed_step(log, "confusion-based visualizations", step_durations):
        confusion_df = pd.DataFrame(confusion_sum, index=classes, columns=classes)
        confusion_df.to_csv(
            os.path.join(eval_dir, "metrics", "confusion_matrix_aggregate.csv")
        )
        _plot_chord_diagram(
            confusion_sum,
            classes,
            os.path.join(eval_dir, "plots", "misclassification_chord.png"),
        )

        _plot_radar(
            class_summary.rename(columns={"f1": "f1"}),
            os.path.join(eval_dir, "plots", "class_radar.png"),
        )

        all_prob_arr = np.vstack(all_probas)
        _plot_prg_curves(
            all_true_arr,
            all_prob_arr,
            classes,
            os.path.join(eval_dir, "plots", "prg_curves.png"),
        )

        _plot_violin_predictions(
            all_true_arr,
            all_prob_arr,
            classes,
            os.path.join(eval_dir, "plots", "prediction_violin.png"),
        )

    with _timed_step(log, "McNemar tests across overlapping folds", step_durations):
        mcnemar_rows = []
        for i in range(num_folds):
            for j in range(i + 1, num_folds):
                if i >= len(all_test_records) or j >= len(all_test_records):
                    continue
                df_i = all_test_records[i][["timestamp", "behavior", "predicted"]]
                df_j = all_test_records[j][["timestamp", "behavior", "predicted"]]
                merged = pd.merge(
                    df_i,
                    df_j,
                    on=["timestamp", "behavior"],
                    suffixes=("_i", "_j"),
                )
                if len(merged) < eval_cfg.overlap_min_samples:
                    continue
                true = merged["behavior"].to_numpy()
                pred_i = merged["predicted_i"].to_numpy()
                pred_j = merged["predicted_j"].to_numpy()
                true_enc = _encode_labels(true, label_to_idx)
                correct_i = pred_i == true_enc
                correct_j = pred_j == true_enc
                b = np.sum(correct_i & ~correct_j)
                c = np.sum(~correct_i & correct_j)
                table = [[0, b], [c, 0]]
                result = mcnemar(table, exact=False, correction=True)
                mcnemar_rows.append(
                    {
                        "fold_i": i + 1,
                        "fold_j": j + 1,
                        "n_overlap": len(merged),
                        "statistic": result.statistic,
                        "p_value": result.pvalue,
                    }
                )
        if mcnemar_rows:
            pd.DataFrame(mcnemar_rows).to_csv(
                os.path.join(eval_dir, "metrics", "mcnemar_fold_pairs.csv"), index=False
            )
        else:
            log("Not enough overlapping samples for McNemar tests.")

    with _timed_step(log, "learning curve analysis", step_durations):
        lc_df = full_df.copy()
        if eval_cfg.learning_curve_max_samples:
            lc_df = lc_df.sample(
                n=min(eval_cfg.learning_curve_max_samples, len(lc_df)),
                random_state=42,
            )
        X_lc = lc_df.drop(columns=["behavior", "timestamp"], errors="ignore")
        y_lc = lc_df["behavior"].to_numpy()
        model = LabelEncodedXGBClassifier(cv_cfg["xgboost_params"])
        train_sizes, train_scores, test_scores = learning_curve(
            model,
            X_lc,
            y_lc,
            train_sizes=eval_cfg.learning_curve_train_sizes,
            cv=eval_cfg.learning_curve_cv,
            scoring=eval_cfg.learning_curve_scoring,
            n_jobs=-1,
        )
        train_mean = train_scores.mean(axis=1)
        test_mean = test_scores.mean(axis=1)
        lc_summary = pd.DataFrame(
            {
                "train_size": train_sizes,
                "train_score": train_mean,
                "test_score": test_mean,
            }
        )
        lc_summary.to_csv(
            os.path.join(eval_dir, "metrics", "learning_curve.csv"), index=False
        )
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(train_sizes, train_mean, marker="o", label="Train")
        ax.plot(train_sizes, test_mean, marker="o", label="Cross-val")
        ax.set_xlabel("Training Size")
        ax.set_ylabel(eval_cfg.learning_curve_scoring)
        ax.set_title("Learning Curve")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(eval_dir, "plots", "learning_curve.png"))
        plt.close(fig)

    with _timed_step(log, "oversampling sensitivity analysis", step_durations):
        oversampling_rows = []
        if eval_cfg.oversampling_enabled:
            base_train, base_test = train_test_split(
                full_df,
                test_size=test_size,
                random_state=random_seed + 1,
                stratify=stratify,
            )
            X_train = base_train.drop(columns=["behavior", "timestamp"], errors="ignore")
            y_train = _encode_labels(base_train["behavior"], label_to_idx)
            X_test = base_test.drop(columns=["behavior", "timestamp"], errors="ignore")
            y_test = _encode_labels(base_test["behavior"], label_to_idx)
            for ratio in eval_cfg.oversampling_ratios:
                X_bal, y_bal = oversample_minority(
                    X_train,
                    y_train,
                    enabled=True,
                    strategy="moderate",
                    ratio=ratio,
                )
                model = XGBClassifier(**cv_cfg["xgboost_params"])
                model.fit(X_bal, y_bal)
                preds = model.predict(X_test)
                oversampling_rows.append(
                    {
                        "ratio": ratio,
                        "accuracy": accuracy_score(y_test, preds),
                        "f1_macro": f1_score(
                            y_test, preds, average="macro", zero_division=0
                        ),
                    }
                )
            pd.DataFrame(oversampling_rows).to_csv(
                os.path.join(eval_dir, "metrics", "oversampling_sensitivity.csv"),
                index=False,
            )

    with _timed_step(log, "calibration curves", step_durations):
        fig, ax = plt.subplots(figsize=(8, 6))
        for idx, cls in enumerate(classes):
            y_bin = (all_true_arr == idx).astype(int)
            frac_pos, mean_pred = calibration_curve(
                y_bin,
                all_prob_arr[:, idx],
                n_bins=eval_cfg.calibration_bins,
            )
            ax.plot(mean_pred, frac_pos, marker="o", label=cls)
        ax.plot([0, 1], [0, 1], "k--")
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Fraction of Positives")
        ax.set_title("Calibration Curves")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(eval_dir, "plots", "calibration_curves.png"))
        plt.close(fig)

    with _timed_step(log, "cost-sensitive error metrics", step_durations):
        cost_cfg = cfg.get("cost_matrix")
        if cost_cfg:
            cost_matrix = pd.DataFrame(cost_cfg, index=classes, columns=classes)
        else:
            cost_matrix = pd.DataFrame(
                np.ones((len(classes), len(classes))) - np.eye(len(classes)),
                index=classes,
                columns=classes,
            )
        avg_cost = _cost_sensitive_metrics(
            all_true_arr, all_pred_arr, classes, cost_matrix
        )
        pd.DataFrame(
            [{"average_cost": avg_cost}]
        ).to_csv(os.path.join(eval_dir, "metrics", "cost_sensitive_metrics.csv"), index=False)

    with _timed_step(log, "transition matrices", step_durations):
        transition_true = pd.DataFrame(0, index=classes, columns=classes)
        transition_pred = pd.DataFrame(0, index=classes, columns=classes)
        for df in all_test_records:
            df_sorted = df.sort_values("timestamp")
            true_seq = df_sorted["behavior"].to_numpy()
            pred_seq = np.array([classes[i] for i in df_sorted["predicted"].to_numpy()])
            for i in range(len(true_seq) - eval_cfg.transition_window):
                from_true = true_seq[i]
                to_true = true_seq[i + eval_cfg.transition_window]
                transition_true.loc[from_true, to_true] += 1
                from_pred = pred_seq[i]
                to_pred = pred_seq[i + eval_cfg.transition_window]
                transition_pred.loc[from_pred, to_pred] += 1
        transition_true.to_csv(
            os.path.join(eval_dir, "metrics", "transition_matrix_true.csv")
        )
        transition_pred.to_csv(
            os.path.join(eval_dir, "metrics", "transition_matrix_pred.csv")
        )
        _plot_transition_matrix(
            transition_true,
            os.path.join(eval_dir, "plots", "transition_true.png"),
            "Observed Behavior Transitions",
        )
        _plot_transition_matrix(
            transition_pred,
            os.path.join(eval_dir, "plots", "transition_pred.png"),
            "Predicted Behavior Transitions",
        )

    with _timed_step(log, "temporal stability analysis", step_durations):
        combined = pd.concat(all_test_records).sort_values("timestamp")
        temporal_rows = []
        for window_df in _temporal_windows(combined, eval_cfg.temporal_window_days):
            if len(window_df) < eval_cfg.temporal_min_samples:
                continue
            y_true_window = _encode_labels(window_df["behavior"], label_to_idx)
            y_pred_window = window_df["predicted"].to_numpy()
            temporal_rows.append(
                {
                    "window_start": window_df["timestamp"].min(),
                    "window_end": window_df["timestamp"].max(),
                    "accuracy": accuracy_score(y_true_window, y_pred_window),
                }
            )
        temporal_df = pd.DataFrame(temporal_rows)
        temporal_df.to_csv(
            os.path.join(eval_dir, "metrics", "temporal_stability.csv"), index=False
        )
        if not temporal_df.empty:
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.plot(temporal_df["window_start"], temporal_df["accuracy"], marker="o")
            ax.set_xlabel("Window Start")
            ax.set_ylabel("Accuracy")
            ax.set_title("Temporal Stability")
            fig.autofmt_xdate()
            fig.tight_layout()
            fig.savefig(os.path.join(eval_dir, "plots", "temporal_stability.png"))
            plt.close(fig)

    with _timed_step(log, "baseline benchmarking", step_durations):
        baseline_rows = []
        for fold_idx in range(1, num_folds + 1):
            train_df, test_df = train_test_split(
                full_df,
                test_size=test_size,
                random_state=random_seed + fold_idx,
                stratify=stratify,
            )
            X_train = train_df.drop(columns=["behavior", "timestamp"], errors="ignore")
            y_train = _encode_labels(train_df["behavior"], label_to_idx)
            X_test = test_df.drop(columns=["behavior", "timestamp"], errors="ignore")
            y_test = _encode_labels(test_df["behavior"], label_to_idx)

            baselines = {
                "dummy": make_pipeline(
                    SimpleImputer(strategy="median"),
                    DummyClassifier(strategy="most_frequent"),
                ),
                "log_reg": make_pipeline(
                    SimpleImputer(strategy="median"),
                    StandardScaler(),
                    LogisticRegression(max_iter=2000),
                ),
                "random_forest": make_pipeline(
                    SimpleImputer(strategy="median"),
                    RandomForestClassifier(n_estimators=200, n_jobs=-1),
                ),
            }
            for name, model in baselines.items():
                model.fit(X_train, y_train)
                preds = model.predict(X_test)
                baseline_rows.append(
                    {
                        "fold": fold_idx,
                        "model": name,
                        "accuracy": accuracy_score(y_test, preds),
                        "f1_macro": f1_score(y_test, preds, average="macro", zero_division=0),
                    }
                )
        baseline_df = pd.DataFrame(baseline_rows)
        baseline_df.to_csv(
            os.path.join(eval_dir, "metrics", "baseline_benchmark.csv"), index=False
        )

        xgb_metrics = metrics_df.set_index("fold")["f1_macro"]
        sig_rows = []
        for model_name in baseline_df["model"].unique():
            model_scores = baseline_df[baseline_df["model"] == model_name].set_index("fold")[
                "f1_macro"
            ]
            common = xgb_metrics.index.intersection(model_scores.index)
            if len(common) < 2:
                continue
            stat, pval = ttest_rel(xgb_metrics.loc[common], model_scores.loc[common])
            sig_rows.append({"baseline": model_name, "t_stat": stat, "p_value": pval})
        if sig_rows:
            pd.DataFrame(sig_rows).to_csv(
                os.path.join(eval_dir, "metrics", "baseline_significance.csv"),
                index=False,
            )

    with _timed_step(log, "hyperparameter sensitivity analysis", step_durations):
        hp_rows = []
        base_train, base_test = train_test_split(
            full_df,
            test_size=test_size,
            random_state=random_seed + 1,
            stratify=stratify,
        )
        X_train = base_train.drop(columns=["behavior", "timestamp"], errors="ignore")
        y_train = _encode_labels(base_train["behavior"], label_to_idx)
        X_test = base_test.drop(columns=["behavior", "timestamp"], errors="ignore")
        y_test = _encode_labels(base_test["behavior"], label_to_idx)
        for lr in eval_cfg.hyperparam_learning_rates:
            for depth in eval_cfg.hyperparam_max_depths:
                params = dict(cv_cfg["xgboost_params"])
                params["learning_rate"] = lr
                params["max_depth"] = depth
                model = XGBClassifier(**params)
                model.fit(X_train, y_train)
                preds = model.predict(X_test)
                hp_rows.append(
                    {
                        "learning_rate": lr,
                        "max_depth": depth,
                        "f1_macro": f1_score(
                            y_test, preds, average="macro", zero_division=0
                        ),
                    }
                )
        hp_df = pd.DataFrame(hp_rows)
        hp_df.to_csv(
            os.path.join(eval_dir, "metrics", "hyperparam_sensitivity.csv"), index=False
        )
        pivot = hp_df.pivot(index="max_depth", columns="learning_rate", values="f1_macro")
        fig, ax = plt.subplots(figsize=(6, 4))
        im = ax.imshow(pivot.values, cmap="viridis")
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns)
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index)
        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                ax.text(
                    j,
                    i,
                    f"{pivot.iloc[i, j]:.2f}",
                    ha="center",
                    va="center",
                    color="white",
                )
        fig.colorbar(im, ax=ax)
        ax.set_xlabel("Learning Rate")
        ax.set_ylabel("Max Depth")
        ax.set_title("Hyperparameter Sensitivity (F1 Macro)")
        fig.tight_layout()
        fig.savefig(os.path.join(eval_dir, "plots", "hyperparam_sensitivity.png"))
        plt.close(fig)

    with _timed_step(log, "confidence threshold recommendations", step_durations):
        threshold_rows = []
        for idx, cls in enumerate(classes):
            fpr, tpr, thresholds = roc_curve(
                (all_true_arr == idx).astype(int), all_prob_arr[:, idx]
            )
            j_scores = tpr - fpr
            best_idx = int(np.argmax(j_scores))
            threshold_rows.append(
                {
                    "class": cls,
                    "best_threshold": thresholds[best_idx],
                    "youden_j": j_scores[best_idx],
                }
            )
        pd.DataFrame(threshold_rows).to_csv(
            os.path.join(eval_dir, "metrics", "roc_thresholds.csv"), index=False
        )

        _plot_decision_curve(
            all_true_arr,
            all_prob_arr,
            classes,
            os.path.join(eval_dir, "plots", "decision_curve.png"),
        )

    with _timed_step(
        log,
        "SHAP and partial dependence plots (if available)",
        step_durations,
    ):
        if importlib.util.find_spec("shap") is not None:
            import shap  # type: ignore

            sample_idx = np.random.default_rng(42).choice(
                len(full_df),
                size=min(eval_cfg.shap_sample_size, len(full_df)),
                replace=False,
            )
            shap_df = full_df.iloc[sample_idx]
            X_shap = shap_df.drop(columns=["behavior", "timestamp"], errors="ignore")
            model = _fit_xgb_with_label_encoder(
                X_shap,
                shap_df["behavior"],
                cv_cfg["xgboost_params"],
            )
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_shap)
            shap.summary_plot(
                shap_values,
                X_shap,
                show=False,
            )
            plt.tight_layout()
            plt.savefig(os.path.join(eval_dir, "plots", "shap_summary.png"))
            plt.close()
        else:
            log("SHAP not installed; skipping SHAP plots.")

        model = _fit_xgb_with_label_encoder(
            X_lc,
            y_lc,
            cv_cfg["xgboost_params"],
        )
        perm_path = os.path.join(eval_dir, "metrics", "fold_01_permutation.csv")
        if os.path.exists(perm_path):
            top_features = (
                pd.read_csv(perm_path)
                .sort_values("importance_mean", ascending=False)
                .head(3)["feature"]
                .tolist()
            )
            if top_features:
                fig, ax = plt.subplots(figsize=(8, 6))
                PartialDependenceDisplay.from_estimator(
                    model,
                    X_lc,
                    features=top_features,
                    kind="both",
                    ax=ax,
                )
                fig.tight_layout()
                fig.savefig(os.path.join(eval_dir, "plots", "partial_dependence.png"))
                plt.close(fig)

    if step_durations:
        log("Step duration summary (slowest first):")
        for name, duration in sorted(step_durations, key=lambda item: item[1], reverse=True):
            log(f"- {name}: {_format_duration(duration)}")

    log("Evaluation complete. Outputs saved to cv_evaluation.")


if __name__ == "__main__":
    main()

