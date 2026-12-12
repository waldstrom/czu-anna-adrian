"""Signed held-out permutation effects with explicit feature grouping and support.

Joint groups use every held-out observation. Single-column diagnostics use a
fixed uniform subsample only, preserving its natural class frequencies; the
observed class support is reported and missing-class effects remain undefined.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix


def _scores(y, predicted, classes):
    matrix = confusion_matrix(y, predicted, labels=classes)
    support = matrix.sum(axis=1)
    called = matrix.sum(axis=0)
    true = np.diag(matrix)
    recall = np.divide(true, support, out=np.full(len(classes), np.nan), where=support>0)
    f1 = np.divide(2.*true, support+called, out=np.full(len(classes), np.nan), where=support>0)
    return {"macro_f1": float(np.nanmean(f1)), "recall": recall, "f1": f1, "support": support}


def heldout_multiscale_importance(bundle, batch, classes, config, fold, model_name, check, predict, spec, progress=None):
    seed = int(config["validation"]["seed"])+fold
    rng = np.random.default_rng(seed)
    live = set(bundle["feature_names"])
    groups = {}
    for record in spec:
        column = record["feature"]
        if column not in live:
            continue
        groups.setdefault(("sensor_family", record["family"]), []).append(column)
        if column.startswith("motion_"):
            scale = column.split("__",1)[0]
        elif column.startswith("ctx_"):
            scale = column.split("__",1)[0]
        else:
            scale = "local_1s"
        groups.setdefault(("context_scale", scale), []).append(column)
    all_x = batch.X.reset_index(drop=True)
    all_y = np.asarray(batch.y)
    whole_pred, _ = predict(bundle, all_x, classes)
    whole_baseline = _scores(all_y, whole_pred, classes)
    maximum = int(config["importance"]["max_samples"])
    selected = np.arange(len(all_x))
    if len(selected) > maximum:
        selected = np.sort(rng.choice(selected, maximum, replace=False))
    sub_x, sub_y = all_x.iloc[selected].reset_index(drop=True), all_y[selected]
    sub_pred = whole_pred[selected]
    sub_baseline = _scores(sub_y, sub_pred, classes)
    output = []
    tasks = [(scope, family, names, all_x, all_y, whole_baseline, "all held-out observations")
             for (scope, family),names in groups.items()]
    if config["importance"].get("individual_features", True):
        tasks += [("feature", column, [column], sub_x, sub_y, sub_baseline, "fixed uniform held-out subsample; class support explicitly reported")
                  for column in bundle["feature_names"]]
    for task_number, (scope, family, columns, X, y, baseline, sampling) in enumerate(tasks, 1):
        if progress:
            progress(task_number-1, len(tasks), scope+": "+family)
        for repeat in range(int(config["importance"]["repeats"])):
            check()
            changed = X.copy()
            order = rng.permutation(len(X))
            changed[columns] = X[columns].to_numpy()[order]
            prediction, _ = predict(bundle, changed, classes)
            measured = _scores(y, prediction, classes)
            for index,label in enumerate(classes):
                support = int(baseline["support"][index])
                output.append({"model": model_name, "fold": fold, "scope": scope, "family": family,
                    "class": label, "repeat": repeat+1, "support": support,
                    "full_heldout_class_support": int(whole_baseline["support"][index]), "n_evaluated": len(X),
                    "recall_drop": float(baseline["recall"][index]-measured["recall"][index]) if support else None,
                    "f1_drop": float(baseline["f1"][index]-measured["f1"][index]) if support else None,
                    "macro_f1_drop": baseline["macro_f1"]-measured["macro_f1"],
                    "baseline_recall": float(baseline["recall"][index]) if support else None,
                    "baseline_f1": float(baseline["f1"][index]) if support else None,
                    "baseline_macro_f1": baseline["macro_f1"], "sampling": sampling,
                    "permuted_columns": len(columns),
                    "permutation": "joint held-out row permutation within one animal fold; signed metric loss, no causal interpretation"})
    if progress:
        progress(len(tasks), len(tasks), "complete")
    return output
