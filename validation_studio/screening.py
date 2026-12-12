"""A single fixed-parameter screening fit, isolated from nested CV evidence.

The frozen animal cohort is chosen from annotation coverage before any fit.
All model selection, inner folds, bootstrap intervals and individual-feature
permutations are deliberately absent from this exploratory phase.
"""
from __future__ import annotations

from copy import deepcopy
from itertools import combinations
import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd

from . import engine
from .features import FeatureBatch, extract_features, feature_spec
from .importance import heldout_multiscale_importance
from .metrics import evaluate
from .runtime import digest, read_json, write_json


PROTOCOL = "fixed-cohort-screening-v1"
FIXED_PARAMS = {
    "xgboost": {"n_estimators": 200, "max_depth": 5, "learning_rate": .08,
                "subsample": .85, "colsample_bytree": .85, "min_child_weight": 2.,
                "reg_alpha": 0., "reg_lambda": 1., "gamma": 0.},
    "random_forest": {"n_estimators": 200, "max_depth": 12,
                      "min_samples_leaf": 2, "max_features": .8, "class_weight": None},
}


def select_screening_animals(audit, count=2):
    """Select a reproducible cohort from support, never from model performance.

    Preserve every observed target class and at least two animals in training.
    Prefer coverage of all classes, then capped support for the three focal
    behaviors. If necessary, reduce cohort size to preserve training coverage.
    This is a development split, not a representative population sample.
    """
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= 3:
        raise ValueError("Screening animal count must be an integer from 1 to 3.")
    classes = set(audit.get("summary", {}).get("modelled_classes", []))
    animals = sorted({str(row["animal_id"]) for row in audit.get("animals", [])})
    if not animals:
        animals = sorted({str(row["animal_id"]) for row in audit.get("coverage", [])})
    if len(animals) < 3 or not classes:
        raise ValueError("Screening requires at least three animals with labelled behavior coverage.")
    support = {animal: {label: 0. for label in classes} for animal in animals}
    for row in audit.get("coverage", []):
        animal, label = str(row["animal_id"]), str(row["label"])
        if animal in support and label in classes:
            support[animal][label] += max(0., float(row.get("seconds", row.get("samples", 0)) or 0))
    for size in range(min(count, len(animals)-2), 0, -1):
        candidates = []
        for cohort in combinations(animals, size):
            rest = set(animals) - set(cohort)
            if any(sum(support[a][label] for a in rest) <= 0 for label in classes):
                continue
            heldout = {label: sum(support[a][label] for a in cohort) for label in classes}
            focal = [heldout.get(label, 0.) for label in ("Running", "Trotting", "Vigilance") if label in classes]
            score = (sum(value > 0 for value in heldout.values()),
                     sum(value >= 5 for value in focal),
                     sum(min(value, 60.) for value in focal),
                     sum(min(value, 60.) for value in heldout.values()))
            candidates.append((score, cohort))
        if candidates:
            # combinations were lexically ordered: equal scores keep that order.
            best = max(candidates, key=lambda row: row[0])
            return list(best[1])
    raise ValueError("No screening cohort leaves every observed behavior in training. Inspect animal-by-behavior coverage before screening.")


def _signature(value):
    import hashlib
    return hashlib.sha256(json.dumps(engine._jsonable(value), sort_keys=True,
                                    separators=(",", ":")).encode()).hexdigest()


def _prepared(path, config, sha, cache):
    resolved = engine._merge(engine.default_config(), config)
    errors = engine._config_errors(resolved)
    if errors:
        raise engine.DatasetValidationError("Invalid screening plan: " + "; ".join(row["message"] for row in errors))
    relevant = deepcopy(resolved)
    for section in ("training", "tuning", "importance", "uncertainty", "deployment", "metadata", "models"):
        relevant.pop(section, None)
    key = _signature({"source": sha, "preparation": relevant})
    saved = cache.get("prepared") if cache is not None else None
    if saved and saved[0] == key:
        frame, audit = saved[1], deepcopy(saved[2])
        audit["config"] = resolved
        return frame, audit
    frame, audit = engine._prepare(path, resolved)
    if cache is not None and audit["ok"]:
        cache["prepared"] = (key, frame, deepcopy(audit))
    return frame, audit


def _batch(rows, config, sha, check, training, cache):
    relevant = {"features": config["features"], "sampling_hz": config["sampling_hz"],
                "timestamp_policy": config.get("timestamp_policy"), "input_stage": config["input_stage"],
                "unlabelled_policy": config.get("unlabelled_policy"), "other_policy": config["other_policy"],
                "label_pooling": config.get("label_pooling"),
                "augmentation": bool(training and config.get("training", {}).get("rare_phase_augmentation"))}
    key = _signature({"source": sha, "rows": engine._row_digest(rows), "settings": relevant})
    batches = cache.setdefault("batches", {}) if cache is not None else {}
    if key not in batches:
        batch = extract_features(rows, config, check, training=training)
        if cache is not None:
            # Bound memory, retaining the recent shared motion/weight matrices.
            while len(batches) >= 4:
                batches.pop(next(iter(batches)))
            batches[key] = batch
        return batch
    return batches[key]


def run_screening(path, config, output_dir, heldout_animals, progress=None,
                  cancelled=None, resume=False, cache=None):
    """Fit once per model and write exact, separately labelled screening data.

    ``config`` is the frozen scientific design, including the later CV budget.
    ``screening.json`` records the actually executed fixed parameters, one split,
    zero tuning fits and no bootstrap. No screening fit is reusable as a CV fold.
    """
    with engine._validation_output_lock(output_dir):
        return _run_screening(path, config, output_dir, heldout_animals, progress,
                              cancelled, resume, cache)


def _run_screening(path, config, output_dir, heldout_animals, progress, cancelled, resume, cache):
    started = time.perf_counter()
    path, out = Path(path), Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    sha = digest(path)
    identity = {"protocol": PROTOCOL, "input_sha256": sha, "config": deepcopy(config),
                "heldout_animals": list(heldout_animals), "fixed_params": FIXED_PARAMS,
                "software": engine._checkpoint_source_fingerprint(), "screening_source": digest(Path(__file__))}
    signature = _signature(identity)
    previous = read_json(out / ".screening_identity.json")
    if previous is not None:
        if not resume:
            raise ValueError("Screening output already exists. Use resume or a fresh directory.")
        if previous.get("signature") != signature:
            raise ValueError("Screening identity changed: source, configuration, holdouts or implementation differ. Use a fresh run.")
        complete = read_json(out / "screening_completion.json")
        if complete:
            required = {"predictions_oof.csv", "analysis_result.json", "config.json", "screening.json",
                        "metrics_summary.json", "partition_isolation.json", "split_manifest.json"}
            required.update("models/"+name+"_screening.joblib" for name in config["models"])
            if (complete.get("signature") != signature or not isinstance(complete.get("files"), dict)
                    or not required <= set(complete["files"])):
                raise ValueError("Screening completion signature or required artifact inventory is invalid.")
            for relative, checksum in complete["files"].items():
                candidate = (out / relative).resolve()
                if not candidate.is_relative_to(out.resolve()) or not candidate.is_file() or digest(candidate) != checksum:
                    raise ValueError("Screening evidence is missing or changed: " + relative)
            result = read_json(out / "analysis_result.json")
            if result is None or result.get("evaluation_kind") != "screening":
                raise ValueError("Saved screening result is invalid.")
            return result
    elif any((out / name).exists() for name in ("analysis_result.json", "predictions_oof.csv", "config.json")):
        raise ValueError("Existing screening output has no verified identity. Use a fresh directory.")

    def check():
        if cancelled and cancelled():
            raise engine.ValidationCancelled("Screening interrupted. Its provisional artifacts are preserved.")

    def emit(stage, message, completed=0, total=1, **extra):
        check()
        if progress:
            progress({"stage": stage, "message": message, "completed": completed, "total": total, **extra})

    write_json(out / ".screening_identity.json", {"signature": signature, **identity})
    emit("audit", "Checking source and frozen screening settings")
    frame, audit = _prepared(path, config, sha, cache)
    if not audit["ok"]:
        raise engine.DatasetValidationError("Screening input audit failed: " + "; ".join(row["message"] for row in audit["errors"]), audit)
    config = audit["config"]
    rows = engine._eligible(frame, config)
    temporal = config["validation"]["strategy"] == "blocked_time"
    if temporal:
        item = engine._folds(rows, config)[0]
        strategy = "fixed_temporal_holdout"
        selection = "First deterministic raw blocked-time fold; within-animal sensitivity, not unseen-animal validation."
    else:
        cohort = set(heldout_animals)
        known = set(rows["_animal"].astype(str))
        if not cohort or len(cohort) != len(heldout_animals) or not cohort <= known or len(known-cohort) < 2:
            raise ValueError("Choose distinct available screening animals and retain at least two animals for training.")
        test_rows = rows.loc[rows["_animal"].isin(cohort)]
        training_rows = rows.loc[~rows["_animal"].isin(cohort)]
        item = (1, training_rows, test_rows, rows.iloc[:0])
        strategy = "fixed_animal_holdout"
        selection = "Frozen animal cohort selected from annotation coverage before fitting; fixed parameters and shared targets across comparable tests."
    fold, train_rows, test_rows, gap = item
    summary = engine._fold_summary(item, config, screening=True)
    screening = {"protocol": PROTOCOL, "strategy": strategy, "selection": selection,
                 "train_animals": summary["train_animals"], "heldout_animals": summary["test_animals"],
                 "planned_animal_cohort": list(heldout_animals), "splits": 1,
                 "model_fits": len(config["models"]), "inner_folds": 0, "tuning_trials": 0,
                 "fixed_params": {name: deepcopy(FIXED_PARAMS[name]) for name in config["models"]},
                 "parameter_source": "Versioned moderate defaults, fixed before examining this run's screening scores.",
                 "importance": "One joint permutation per sensor/scale group within each held-out animal; all eligible targets retained. Individual columns deferred to CV.",
                 "bootstrap_repeats": 0, "seed": int(config["validation"]["seed"]),
                 "planned_cv_tuning_trials": int(config["tuning"]["trials"]),
                 "source_sha256": sha, "identity_signature": signature}
    write_json(out / "screening.json", screening)
    write_json(out / "config.json", {**config, "screening_execution": screening})
    write_json(out / "audit.json", audit)
    write_json(out / "identity_crosswalk.json", audit["identity"])
    pd.DataFrame(audit.get("coverage", [])).to_csv(out / "source_coverage.csv", index=False)
    pd.DataFrame(feature_spec(config)).to_csv(out / "feature_definitions.csv", index=False)
    emit("features", "Constructing partition-local screening features; no inner folds")
    train = _batch(train_rows, config, sha, check, True, cache)
    test = _batch(test_rows, config, sha, check, False, cache)
    if train.X.empty or test.X.empty:
        raise engine.DatasetValidationError("The screening split has no eligible training or test windows. Review class duration and window settings.")
    isolation = {"strategy": strategy, "screening": True, "raw_split": summary["isolation"],
                 "training_features": engine._verify_feature_isolation(train_rows, train, config),
                 "test_features": engine._verify_feature_isolation(test_rows, test, config), "inner_folds": []}
    write_json(out / "partition_isolation.json", isolation)
    summary.update(train_windows=len(train.X), test_windows=len(test.X), inner_folds=[],
                   train_class_windows=pd.Series(train.y).value_counts().to_dict(),
                   test_class_windows=pd.Series(test.y).value_counts().to_dict(),
                   augmented_training_windows=int(train.meta.get("augmented_phase", pd.Series(dtype=bool)).sum()))
    write_json(out / "split_manifest.json", [summary])
    classes = sorted(set(engine._pooled_labels(rows.loc[engine._target_mask(rows["_label"], config), "_label"].to_numpy(), config)))
    write_json(out / "probability_columns.json", {"probability_"+str(i): name for i, name in enumerate(classes)})
    pre_seconds = time.perf_counter()-started
    warnings = list(audit["warnings"])
    missing_train = sorted(set(classes)-set(train.y))
    if missing_train:
        warnings.append({"code": "screening_training_support", "message": "No eligible training windows for: " + ", ".join(missing_train) + ". Their screening performance cannot establish learnability."})
    warnings.append({"code": "screening_only", "message": "Exploratory screening with fixed parameters. These scores support discussion; they do not confirm a hypothesis or provide final generalization estimates."})
    predictions, metrics, importance, runtimes = [], {}, [], []
    (out / "models").mkdir(exist_ok=True)
    for model_index, name in enumerate(config["models"]):
        emit("screening_fit", "Fitting " + name + " once with fixed settings", model_index, len(config["models"]))
        begin = time.perf_counter()
        bundle = engine._fit(train, name, deepcopy(FIXED_PARAMS[name]), config, int(config["validation"]["seed"]))
        fitting = time.perf_counter()-begin
        check()
        predicted, probabilities = engine._predict(bundle, test.X, classes)
        table = test.meta.copy()
        table["model"], table["fold"], table["prediction"] = name, 1, predicted
        for i in range(len(classes)):
            table["probability_"+str(i)] = probabilities[:, i]
        predictions.append(table)
        pooled = evaluate(test.y, predicted, probabilities, classes, test.meta)
        per_animal = []
        for animal, group in table.groupby("animal_id", sort=True):
            per_animal.append({"animal_id": str(animal), **evaluate(group["label"], group["prediction"],
                group[["probability_"+str(i) for i in range(len(classes))]].to_numpy(), classes, group)})
        metrics[name] = {"pooled": pooled, "per_animal": per_animal,
                         "bootstrap": {"intervals": {}, "repeats": 0,
                            "limitation": "No inferential uncertainty is estimated from a screening split."},
                         "training_balance": bundle["training_balance"], "missing_training_classes": missing_train}
        joblib.dump({**bundle, "config": config, "classes": classes, "screening": screening,
                     "purpose": "Exploratory screening model only, not a CV fold or deployment fit", "input_sha256": sha},
                    out / "models" / (name+"_screening.joblib"))
        pd.concat(predictions, ignore_index=True).to_csv(out / "predictions_oof.csv", index=False)
        write_json(out / "metrics_summary.json", metrics)
        importance_start = time.perf_counter()
        if config["importance"].get("enabled", True):
            fast = deepcopy(config)
            fast["importance"].update(repeats=1, individual_features=False, detail="multiscale")
            for animal_index, animal in enumerate(sorted(test.meta["animal_id"].unique()), 1):
                ix = np.flatnonzero(test.meta["animal_id"].to_numpy() == animal)
                subset = FeatureBatch(test.X.iloc[ix].reset_index(drop=True), test.y[ix],
                                      test.meta.iloc[ix].reset_index(drop=True), test.diagnostics)
                values = heldout_multiscale_importance(bundle, subset, classes, fast, animal_index, name,
                    check, engine._predict, feature_spec(config),
                    lambda done, total, group: emit("importance", f"{name}: grouped screening importance for {animal} · {group}", done, total))
                importance.extend({**row, "fold": 1, "animal_id": str(animal)} for row in values)
        runtimes.append({"model": name, "fold": 1, "preprocessing_seconds_shared": pre_seconds,
                         "tuning_seconds": 0., "fit_seconds": fitting,
                         "importance_seconds": time.perf_counter()-importance_start,
                         "train_windows": len(train.X), "test_windows": len(test.X),
                         "threads": int(config["tuning"]["threads"])})
    if importance:
        pd.DataFrame(importance).to_csv(out / "importance_raw.csv", index=False)
    per_class = [{"model": name, **record} for name, group in metrics.items() for record in group["pooled"]["per_class"]]
    per_animal = [{"model": name, **{k: v for k,v in record.items() if k not in {"confusion_matrix", "per_class", "averaging"}}}
                  for name, group in metrics.items() for record in group["per_animal"]]
    pd.DataFrame(per_class).to_csv(out / "metrics_per_class.csv", index=False)
    pd.DataFrame(per_animal).to_csv(out / "metrics_per_animal.csv", index=False)
    pd.DataFrame(runtimes).to_csv(out / "timings.csv", index=False)
    limitations = [
        "All results in this page are exploratory screening with fixed model settings and one split. There are no inner folds, tuning trials or confidence intervals.",
        ("The first deterministic raw temporal fold was frozen before performance. This is a within-animal development split. Actual eligible class, animal and annotation-bout support is shown."
         if temporal else "The animal cohort was chosen from raw annotation coverage, before performance. This is a development split and may not represent the animal population. Actual eligible class, animal and annotation-bout support is shown."),
        "Repeated feature selection using this cohort can overfit it. Later CV on the same animals does not erase that selection. The original manuscript primary analysis is retained.",
        "Raw signal rows were partitioned before feature construction. Learned imputation, class weights and overlapping rare-behavior alignments use training data only. Test targets retain their original grid.",
        "Group importance uses all eligible targets and one permutation within each held-out animal. Signed effects describe model reliance; correlated features and time dependence prevent causal interpretation.",
        "Macro F1 averages classes present in the evaluated targets. Missing classes are shown as unavailable and cannot support a negative or positive conclusion.",
        "Running + Trotting defines a different six-class task. Both predictions and truth must be mapped to the same six labels for its matched comparison.",
        "Saved screening models and predictions never count as completed tuned CV folds.",
    ]
    if temporal:
        limitations.append("This temporal split contains the same animals on both sides. Its results describe held-out recording intervals, not generalization to unseen animals. Gap duration does not prove independence.")
    result = {"status": "completed", "evaluation_kind": "screening", "phase": "screening",
              "summary": {**audit["summary"], "outer_folds": 1, "inner_folds": 0, "tuning_trials": 0,
                          "strategy": strategy, "input_sha256": sha, "elapsed_seconds": time.perf_counter()-started,
                          "models": config["models"], "configuration": config["features"]},
              "screening": screening, "metrics": metrics, "models": metrics, "folds": [summary],
              "limitations": limitations, "warnings": warnings, "runtime": runtimes,
              "confusion_matrices": {name: group["pooled"]["confusion_matrix"] for name,group in metrics.items()},
              "partition_isolation": {"file": "partition_isolation.json", "new_processing_checks_passed": True,
                                      "outer_folds_checked": 1, "inner_folds_checked": 0, "screening": True}}
    files = {p.relative_to(out).as_posix(): digest(p) for p in sorted(out.rglob("*"))
             if p.is_file() and not any(part.startswith(".") for part in p.relative_to(out).parts)
             and p.name not in {"screening_completion.json", "analysis_result.json", "report.json", "index.html"}}
    result["artifacts"] = [{"filename": name, "sha256": checksum, "size_bytes": (out/name).stat().st_size}
                           for name,checksum in files.items()]
    write_json(out / "analysis_result.json", result)
    write_json(out / "report.json", result)
    files["analysis_result.json"] = digest(out / "analysis_result.json")
    write_json(out / "screening_completion.json", {"signature": signature, "files": files})
    emit("completed", "Exploratory screening complete; nested CV is separate", 1, 1)
    return result
