"""A single fixed-parameter screening fit, isolated from nested CV evidence.

The frozen animal cohort is chosen from annotation coverage before any fit.
All model selection, inner folds, bootstrap intervals and individual-feature
permutations are deliberately absent from this exploratory phase.
"""
from __future__ import annotations

from copy import deepcopy
from functools import partial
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
from .source_identity import verified_digest


PROTOCOL = "fixed-cohort-screening-v1"
FIXED_PARAMS = {
    "xgboost": {"n_estimators": 200, "max_depth": 5, "learning_rate": .08,
                "subsample": .85, "colsample_bytree": .85, "min_child_weight": 2.,
                "reg_alpha": 0., "reg_lambda": 1., "gamma": 0.},
    "random_forest": {"n_estimators": 200, "max_depth": 12,
                      "min_samples_leaf": 2, "max_features": "sqrt", "class_weight": None},
}


def screening_cohort(audit, count=1):
    """Find the most typical behavioral time budget without using model scores.

    Each individual contributes one distribution regardless of recording length.
    Distance is total variation against the other animals' mean proportions.
    Choose the nearest feasible individuals, retaining every label in training.
    """
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= 3:
        raise ValueError("Screening animal count must be an integer from 1 to 3.")
    classes = sorted(set(audit.get("summary", {}).get("modelled_classes", [])))
    animals = sorted({str(r["animal_id"]) for r in audit.get("animals") or audit.get("coverage", [])})
    if len(animals) < 3 or not classes:
        raise ValueError("Screening requires at least three animals with labelled behavior coverage.")
    support = {a: dict.fromkeys(classes, 0.) for a in animals}
    for row in audit.get("coverage", []):
        animal, label = str(row["animal_id"]), str(row["label"])
        if animal in support and label in classes:
            support[animal][label] += max(0., float(row.get("seconds", row.get("samples", 0)) or 0))
    totals = {a: sum(support[a].values()) for a in animals}
    usable = [a for a in animals if totals[a] > 0]
    if len(usable) < 3:
        raise ValueError("Screening requires at least three animals with positive labelled support.")
    proportions = {a: {k: support[a][k] / totals[a] for k in classes} for a in usable}

    def keeps_training(cohort):
        train = [a for a in usable if a not in cohort]
        return len(train) >= 2 and all(any(support[a][k] > 0 for a in train) for k in classes)

    ranking = []
    for animal in usable:
        others = {k: sum(proportions[a][k] for a in usable if a != animal)/(len(usable)-1)
                  for k in classes}
        distance = .5 * sum(abs(proportions[animal][k] - others[k]) for k in classes)
        ranking.append({"animal_id": animal, "distance": distance, "eligible": keeps_training([animal]),
                        "labelled_seconds": totals[animal], "proportions": proportions[animal],
                        "other_animal_mean": others, "classes_present": sum(v > 0 for v in proportions[animal].values())})
    ranking.sort(key=lambda r: (round(r["distance"], 12), -r["classes_present"], -r["labelled_seconds"], r["animal_id"]))
    for size in range(min(count, len(usable)-2), 0, -1):
        groups = (g for g in combinations([r for r in ranking if r["eligible"]], size)
                  if keeps_training({r["animal_id"] for r in g}))
        best = min(groups, key=lambda g: round(sum(r["distance"] for r in g), 12), default=None)
        if best:
            return [r["animal_id"] for r in best], ranking
    raise ValueError("No screening cohort leaves every observed behavior in training. Inspect animal-by-behavior coverage before screening.")


def select_screening_animals(audit, count=1):
    return screening_cohort(audit, count)[0]


def _signature(value):
    import hashlib
    return hashlib.sha256(json.dumps(engine._jsonable(value), sort_keys=True,
                                    separators=(",", ":")).encode()).hexdigest()


def _prepared(path, config, sha, cache, progress=None):
    resolved = engine._merge(engine.default_config(), config)
    errors = engine._config_errors(resolved)
    if errors:
        raise engine.DatasetValidationError("Invalid screening plan: " + "; ".join(row["message"] for row in errors))
    if cache is None:
        return engine._prepare(path, resolved, progress=progress)
    relevant = {k: v for k, v in resolved.items()
                if k not in {"training", "tuning", "importance", "uncertainty", "deployment", "models", "metadata", "features"}}
    # Only the magnetic switch changes the raw columns read and validated.
    # Pose, context widths and gait affect extraction and the report notices.
    sensors = engine.effective_sensor_flags(resolved)
    relevant["decimal_separator"] = resolved.get("metadata", {}).get("decimal_separator")
    shared = resolved.get("timestamp_policy") == "exact_elapsed"
    if shared:
        relevant.pop("label_pooling", None)
    key = _signature({"source": sha, "filename": Path(path).name, "preparation": relevant})
    saved = cache.get("prepared")
    if saved is None or saved[0] != key or (sensors["include_magnetometer"] and "mag_x" not in saved[1]):
        # Release the old raw frame before reading another. The cached feature
        # matrices also depend on its sensor mappings, timestamps and parsed values.
        del saved
        cache.pop("prepared", None)
        cache.pop("batches", None)
        original = {**resolved, "label_pooling": "off"} if shared else resolved
        frame, audit = engine._prepare(path, original, include_design_notices=False, progress=progress)
        if not audit["ok"]:
            return frame, audit
        cache["prepared"] = (key, frame, audit)
    elif progress:
        progress({"stage": "raw_cache", "rows": len(saved[1]),
                  "message": f"Reusing {len(saved[1]):,} audited sensor rows from this worker’s memory."})
    _, frame, source_audit = cache["prepared"]
    if not sensors["include_magnetometer"] and "mag_x" in frame:
        # Match the freshly read no-magnetometer schema without duplicating
        # every retained raw column. Extraction treats these arrays as read-only.
        frame = pd.DataFrame({name: frame[name] for name in frame
                              if name not in {"mag_x", "mag_y", "mag_z"}}, index=frame.index, copy=False)
    audit = deepcopy(source_audit)
    resolved["columns"] = audit["config"]["columns"]
    audit["config"] = resolved
    audit["effective_sensor_flags"] = sensors
    audit["warnings"].extend(engine._design_notices(resolved, audit["summary"]["animal_count"]))
    if shared and resolved.get("label_pooling") == "locomotion":
        labels = audit["summary"]["modelled_classes"]
        audit["summary"]["modelled_classes"] = sorted(set(engine._pooled_labels(labels, resolved).tolist()))
    return frame, audit


def _batch(rows, config, sha, check, training, cache, progress=None):
    share_labels = cache is not None and config.get("timestamp_policy") == "exact_elapsed"
    relevant = {"features": config["features"], "sampling_hz": config["sampling_hz"],
                "timestamp_policy": config.get("timestamp_policy"), "input_stage": config["input_stage"],
                "unlabelled_policy": config.get("unlabelled_policy"), "other_policy": config["other_policy"],
                "label_pooling": "off" if share_labels else config.get("label_pooling"),
                "augmentation": bool(training and config.get("training", {}).get("rare_phase_augmentation"))}
    key = _signature({"source": sha, "rows": engine._row_digest(rows), "settings": relevant})
    batches = cache.setdefault("batches", {}) if cache is not None else {}
    partition = "training" if training else "held-out"
    if key not in batches:
        if progress:
            progress({"stage": "feature_extract", "rows": len(rows), "message":
                      f"Extracting {partition} features for {len(rows):,} sensor rows with a budget of {config['tuning']['threads']} threads."})
        source_config = {**config, "label_pooling": "off"} if share_labels else config
        batch = extract_features(rows, source_config, check, training=training)
        if cache is not None:
            # Bound memory, retaining the recent shared motion/weight matrices.
            while len(batches) >= 4:
                batches.pop(next(iter(batches)))
            batches[key] = batch
    else:
        batch = batches[key]
        if progress:
            progress({"stage": "feature_cache", "windows": len(batch.X), "columns": len(batch.X.columns),
                      "message": f"Reusing the {partition} feature table from memory ({len(batch.X):,} windows × {len(batch.X.columns)} columns)."})
    if share_labels and config.get("label_pooling") == "locomotion" and len(batch.y):
        labels = engine._pooled_labels(batch.y, config)
        meta = batch.meta.assign(original_label=batch.y.copy(), label=labels)
        return FeatureBatch(batch.X, labels, meta, batch.diagnostics)
    return batch


def run_screening(path, config, output_dir, heldout_animals, progress=None,
                  cancelled=None, resume=False, cache=None, *, execution=None):
    """Fit once per model and write exact, separately labelled screening data.

    ``config`` is the frozen scientific design, including the later CV budget.
    ``screening.json`` records the actually executed fixed parameters, one split,
    zero tuning fits and no bootstrap. No screening fit is reusable as a CV fold.
    """
    with engine._validation_output_lock(output_dir):
        return _run_screening(path, config, output_dir, heldout_animals, progress,
                              cancelled, resume, cache, execution)


def _run_screening(path, config, output_dir, heldout_animals, progress, cancelled, resume, cache, execution=None):
    started = time.perf_counter()
    path, out = Path(path), Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    sha = verified_digest(path)
    identity = {"protocol": PROTOCOL, "input_sha256": sha, "config": deepcopy(config),
                "heldout_animals": list(heldout_animals), "fixed_params": FIXED_PARAMS,
                "software": engine._checkpoint_source_fingerprint(), "screening_source": digest(Path(__file__))}
    runtime = engine._execution_identity(execution, config, {"quick"})
    if runtime:
        identity["execution"] = runtime
    fit_model = partial(engine._fit, device=runtime["device"]) if runtime else engine._fit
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
    frame, audit = _prepared(path, config, sha, cache, progress=progress)
    if not audit["ok"]:
        raise engine.DatasetValidationError("Screening input audit failed: " + "; ".join(row["message"] for row in audit["errors"]), audit)
    if audit["file_info"]["sha256"] != sha:
        raise engine.DatasetValidationError("The registered source changed during screening preparation.")
    config = audit["config"]
    # Revised-source screens retain every row as sensor context. This frame
    # stays read-only while the animal/time split constructs its own partitions.
    rows = frame if config.get("unlabelled_policy") == "context_only" else engine._eligible(frame, config)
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
    emit("split", f"{strategy}: {len(train_rows):,} training rows, {len(test_rows):,} held-out rows "
         f"({', '.join(summary['test_animals'])}), {len(gap):,} embargoed rows.")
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
    if runtime:
        screening["execution"] = runtime
    write_json(out / "screening.json", screening)
    write_json(out / "config.json", {**config, "screening_execution": screening})
    write_json(out / "audit.json", audit)
    write_json(out / "identity_crosswalk.json", audit["identity"])
    pd.DataFrame(audit.get("coverage", [])).to_csv(out / "source_coverage.csv", index=False)
    pd.DataFrame(feature_spec(config)).to_csv(out / "feature_definitions.csv", index=False)
    feature_start = time.perf_counter()
    threads = config["tuning"]["threads"]
    emit("features", f"Preparing training features from {len(train_rows):,} rows (CPU budget {threads})",
         0, 2)
    if execution and execution.get("feature_cache"):
        from .apollo_cache import apollo_partition_extractor
        build = apollo_partition_extractor(frame, config, extract_features, directory=execution["feature_cache"],
                                           source_sha=sha, progress=progress)
    else:
        def build(rows, settings, check_cancel, *, training=False):
            return _batch(rows, settings, sha, check_cancel, training, cache, progress=progress)
    train = build(train_rows, config, check, training=True)
    emit("features", f"Training table ready ({len(train.X):,} windows). "
         f"Preparing held-out features from {len(test_rows):,} rows", 1, 2)
    test = build(test_rows, config, check)
    if train.X.empty or test.X.empty:
        raise engine.DatasetValidationError("The screening split has no eligible training or test windows. Review class duration and window settings.")
    isolation = {"strategy": strategy, "screening": True, "raw_split": summary["isolation"],
                 "training_features": engine._verify_feature_isolation(train_rows, train, config),
                 "test_features": engine._verify_feature_isolation(test_rows, test, config), "inner_folds": []}
    table_seconds = time.perf_counter() - feature_start
    emit("feature_check", f"Verified partition isolation. Training table {len(train.X):,} × {len(train.X.columns)}, "
         f"held-out table {len(test.X):,} × {len(test.X.columns)}. Feature preparation and checks took {table_seconds:.2f} s.")
    write_json(out / "partition_isolation.json", isolation)
    summary.update(train_windows=len(train.X), test_windows=len(test.X), inner_folds=[],
                   train_class_windows=pd.Series(train.y).value_counts().to_dict(),
                   test_class_windows=pd.Series(test.y).value_counts().to_dict(),
                   augmented_training_windows=int(train.meta.get("augmented_phase", pd.Series(dtype=bool)).sum()))
    write_json(out / "split_manifest.json", [summary])
    classes = sorted(set(engine._pooled_labels(rows.loc[engine._target_mask(rows["_label"], config), "_label"].unique(), config)))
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
        emit("screening_fit", f"Fitting {name} on {len(train.X):,} training windows with fixed settings "
             f"({FIXED_PARAMS[name]['n_estimators']} trees, {threads} threads).",
             model_index, len(config["models"]), model=name)
        begin = time.perf_counter()
        bundle = fit_model(train, name, deepcopy(FIXED_PARAMS[name]), config, int(config["validation"]["seed"]))
        fitting = time.perf_counter()-begin
        emit("predict", f"{name} fitted in {fitting:.2f} s. Predicting {len(test.X):,} held-out windows.",
             model=name, windows=len(test.X))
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
                         **({"fit_backend": bundle["fit_backend"]} if runtime else {}),
                         "bootstrap": {"intervals": {}, "repeats": 0,
                            "limitation": "No inferential uncertainty is estimated from a screening split."},
                         "training_balance": bundle["training_balance"], "missing_training_classes": missing_train}
        joblib.dump({**bundle, "config": config, "classes": classes, "screening": screening,
                     "purpose": "Exploratory screening model only, not a CV fold or deployment fit", "input_sha256": sha},
                    out / "models" / (name+"_screening.joblib"))
        pd.concat(predictions, ignore_index=True).to_csv(out / "predictions_oof.csv", index=False)
        write_json(out / "metrics_summary.json", metrics)
        emit("screening_metrics", f"{name}: saved the model, held-out predictions and scores. "
             f"Macro F1 {pooled['macro_f1']:.3f}, accuracy {pooled['accuracy']:.3f}.", model=name)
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
                    lambda done, total, group: emit("importance", f"{name}: grouped screening importance for {animal} · {group}",
                        done, total, model=name, animal=str(animal), group=group, group_index=done, group_total=total))
                importance.extend({**row, "fold": 1, "animal_id": str(animal)} for row in values)
        runtimes.append({"model": name, "fold": 1, "preprocessing_seconds_shared": pre_seconds,
                         "feature_tables_and_checks_seconds_shared": table_seconds,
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
