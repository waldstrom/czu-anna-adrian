"""Explicit class support and conditional animal-cluster uncertainty.

No repeated-fold t tests or inferential p values are produced. The bootstrap
resamples animals' fixed out-of-fold predictions; it does not refit models or
estimate the uncertainty caused by choosing a different training sample.
"""
from __future__ import annotations

import json
import warnings
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, cohen_kappa_score,
    confusion_matrix, f1_score, matthews_corrcoef, roc_auc_score)


def finite(value):
    return float(value) if value is not None and np.isfinite(value) else None


def evaluate(y, predicted, probabilities, classes, meta=None):
    y, predicted = np.asarray(y, dtype=str), np.asarray(predicted, dtype=str)
    n = len(y)
    matrix = confusion_matrix(y, predicted, labels=classes)
    rows = []
    for i, label in enumerate(classes):
        support = int((y == label).sum())
        called = int((predicted == label).sum())
        tp = int(matrix[i, i])
        # A class not observed in this test set has no estimated class metrics.
        precision = tp / called if support and called else None
        recall = tp / support if support else None
        f1 = 2 * tp / (support + called) if support else None
        binary = (y == label).astype(int)
        auc, ap = None, None
        if 0 < support < n and probabilities is not None:
            auc = finite(roc_auc_score(binary, probabilities[:, i]))
            ap = finite(average_precision_score(binary, probabilities[:, i]))
        animals, bouts = None, None
        if meta is not None and len(meta):
            selected = meta.loc[y == label]
            animals = int(selected["animal_id"].nunique())
            bouts = len(set(b for ids in selected["bout_ids"] for b in json.loads(ids)))
        rows.append({"label": str(label), "support": support, "predicted_support": called,
            "true_positives": tp, "precision": finite(precision), "recall": finite(recall),
            "f1": finite(f1), "auc_ovr": auc, "average_precision": ap,
            "animals": animals, "bouts": bouts})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        kappa = cohen_kappa_score(y, predicted, labels=classes) if n else np.nan
    valid_f1 = [r["f1"] for r in rows if r["f1"] is not None]
    valid_auc = [r["auc_ovr"] for r in rows if r["auc_ovr"] is not None]
    valid_ap = [r["average_precision"] for r in rows if r["average_precision"] is not None]
    row_sums = matrix.sum(axis=1, keepdims=True)
    norm = np.divide(matrix, row_sums, out=np.full(matrix.shape, np.nan), where=row_sums != 0)
    return {"n_windows": n, "accuracy": finite(accuracy_score(y, predicted)) if n else None,
        "macro_f1": finite(np.mean(valid_f1)) if valid_f1 else None,
        "mcc": finite(matthews_corrcoef(y, predicted)) if n else None,
        "kappa": finite(kappa), "auc_ovr_macro": finite(np.mean(valid_auc)) if valid_auc else None,
        "average_precision_macro": finite(np.mean(valid_ap)) if valid_ap else None,
        "auc_eligible_classes": len(valid_auc), "per_class": rows,
        "confusion_matrix": {"labels": list(classes), "matrix": matrix.tolist(),
             "normalised": [[finite(x) for x in row] for row in norm]},
        "averaging": "Macro F1 averages classes present in this test set. ROC AUC and average precision average classes having both positives and negatives. Undefined metrics are null; precision is null when no predictions are positive."}


def basic_scores(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    return {"accuracy": float(np.mean(y == pred)),
            "macro_f1": float(f1_score(y, pred, labels=np.unique(y), average="macro", zero_division=0))}


def _cluster_score_counts(y, predicted, indices):
    """Store sufficient counts for fixed-prediction, whole-animal resampling.

    Counts are true support, predicted support and true positives for each
    class. Summing an animal's counts once for every time it is drawn is
    exactly the same contingency table as concatenating its observations.
    Predictions outside the observed truth labels still count as errors.
    """
    y, predicted = np.asarray(y), np.asarray(predicted)
    classes, truth = np.unique(y, return_inverse=True)
    called = np.searchsorted(classes, predicted)
    known = called < len(classes)
    known[known] &= classes[called[known]] == predicted[known]
    correct = y == predicted
    result = {}
    for animal, ix in indices.items():
        result[animal] = np.stack((
            np.bincount(truth[ix], minlength=len(classes)),
            np.bincount(called[ix][known[ix]], minlength=len(classes)),
            np.bincount(truth[ix][correct[ix]], minlength=len(classes))))
    return result


def _scores_from_counts(counts):
    support, called, true_positive = counts
    observed = support > 0
    # As in basic_scores, macro F1 includes only classes present in the
    # resampled truth, even if other classes were predicted in that sample.
    f1 = 2.0 * true_positive[observed] / (support[observed] + called[observed])
    return {"accuracy": float(true_positive.sum() / support.sum()),
            "macro_f1": float(np.mean(f1))}


def cluster_bootstrap(y, predicted, animals, repeats=1000, seed=42, check_cancel=None):
    animals = np.asarray(animals, dtype=str)
    unique = np.unique(animals)
    idx = {a: np.flatnonzero(animals == a) for a in unique}
    result = {"method": "percentile bootstrap of whole animals' fixed out-of-fold predictions",
        "animals": len(unique), "repeats": int(repeats), "seed": int(seed), "intervals": {},
        "limitation": "Conditional on the observed animals and already-fitted models. Does not include retraining uncertainty or correct overlapping training-set dependence. With only seven animals these descriptive intervals can be unstable; they are not population-level guarantees."}
    if len(unique) < 2 or repeats < 2:
        result["limitation"] += " At least two animals and two resamples are required; no interval calculated."
        return result
    rng = np.random.default_rng(seed)
    vals = {"accuracy": [], "macro_f1": []}
    # Retain scikit-learn's target validation once, outside the resamples.
    basic_scores(y, predicted)
    counts = _cluster_score_counts(y, predicted, idx)
    for i in range(int(repeats)):
        if check_cancel and i % 25 == 0:
            check_cancel()
        chosen = rng.choice(unique, len(unique), replace=True)
        scores = _scores_from_counts(np.sum([counts[a] for a in chosen], axis=0))
        for key in vals:
            vals[key].append(scores[key])
    result["intervals"] = {k: {"lower": float(np.quantile(v, .025)), "upper": float(np.quantile(v, .975)),
        "level": .95} for k, v in vals.items()}
    return result


def paired_comparison(a, b, model_a, model_b, repeats=1000, seed=42, check_cancel=None, progress=None):
    keys = ["animal_id", "session_id", "raw_start_row", "raw_end_row"]
    left = a.sort_values(keys).reset_index(drop=True)
    right = b.sort_values(keys).reset_index(drop=True)
    if not left[keys + ["label"]].equals(right[keys + ["label"]]):
        raise ValueError("Paired comparison requires identical held-out observations and labels.")
    y, pa, pb = left["label"].to_numpy(), left["prediction"].to_numpy(), right["prediction"].to_numpy()
    animals = left["animal_id"].to_numpy()
    unique = np.unique(animals)
    sa, sb = basic_scores(y, pa), basic_scores(y, pb)
    result = {"model_a": model_a, "model_b": model_b, "direction": "model_a minus model_b",
        "pooled_difference": {k: sa[k] - sb[k] for k in sa}, "per_animal": [],
        "conditional_bootstrap_intervals": {},
        "limitation": "Matched observations and the same resampled animal clusters for both models. Fixed predictions, no retraining, no p values; seven animals limit inference."}
    indices = {animal: np.flatnonzero(animals == animal) for animal in unique}
    for animal, ix in indices.items():
        aa, bb = basic_scores(y[ix], pa[ix]), basic_scores(y[ix], pb[ix])
        result["per_animal"].append({"animal_id": str(animal), **{k: aa[k] - bb[k] for k in aa}})
    if len(unique) >= 2 and repeats >= 2:
        vals = {"accuracy": [], "macro_f1": []}
        rng = np.random.default_rng(seed)
        counts_a = _cluster_score_counts(y, pa, indices)
        counts_b = _cluster_score_counts(y, pb, indices)
        total = int(repeats)
        if progress:
            progress(0, total)
        for i in range(total):
            if check_cancel and i % 25 == 0:
                check_cancel()
            chosen = rng.choice(unique, len(unique), replace=True)
            aa = _scores_from_counts(np.sum([counts_a[v] for v in chosen], axis=0))
            bb = _scores_from_counts(np.sum([counts_b[v] for v in chosen], axis=0))
            for k in vals:
                vals[k].append(aa[k] - bb[k])
            if progress and ((i + 1) % 25 == 0 or i + 1 == total):
                progress(i + 1, total)
        result["conditional_bootstrap_intervals"] = {k: {"lower": float(np.quantile(v, .025)),
            "upper": float(np.quantile(v, .975)), "level": .95} for k, v in vals.items()}
    return result

