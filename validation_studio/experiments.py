"""Prespecified reviewer experiments around one baseline configuration.

This is an explicit, bounded one-factor-at-a-time campaign, not a parameter
grid or an outer-test model-selection mechanism. Configuration comparisons
retain their native window metrics and additionally compare predictions on
the same original annotated sample times. Uncertainty resamples whole animals
conditional on the already-fitted out-of-fold predictions; no p values or
automatic winner are produced.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time
from typing import Callable

import numpy as np
import pandas as pd

from .engine import (DatasetValidationError, ValidationCancelled, _config_errors,
    _eligible, _fold_summary, _folds, _jsonable, _merge, _prepare, _sha,
    _write_json, default_config, run_validation)
from .features import feature_spec, effective_sensor_flags


def default_plan() -> dict:
    """The review preset. Nothing runs until the explicit campaign launch."""
    return {"temporal_windows": [0.1, 1.0, 2.0, 3.0],
            "acquisition_hz": [10.0, 5.0, 2.0, 1.0],
            "feature_sets": ["combined", "acceleration", "invariant"],
            "sensor_ablations": ["without_magnetometer", "without_vedba", "without_both"],
            "pose_addition": True, "other_policies": [], "temporal_holdout": False,
            "skip_invalid": False, "allow_preprocessed_rate_diagnostic": False,
            "rate_filter_policy": "preserve_duration"}


def _fingerprint(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _evaluation_key(config):
    def canonical_numbers(value):
        # JSON.stringify emits whole-valued browser numbers as integers, while
        # generated scenarios use floats. Their numerical settings are equal.
        # Preserve booleans and literal strings (including animal IDs): neither
        # is a numeric setting, and Python's bool/int equality is inappropriate.
        if isinstance(value, dict):
            return {key: canonical_numbers(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [canonical_numbers(item) for item in value]
        if isinstance(value, float) and value.is_integer():
            return int(value)
        return value

    copy = deepcopy(config)
    copy["deployment"]["fit_final"] = False
    # Acceleration-only is the same axis representation as combined with all
    # magnetic predictors disabled. Retain one evaluation and all request aliases.
    flags = effective_sensor_flags(copy)
    copy["features"].update(flags)
    if copy["features"]["feature_set"] == "acceleration":
        copy["features"]["feature_set"] = "combined"
    return _fingerprint(canonical_numbers(copy))


def _number_label(value):
    return format(float(value), ".8g").replace(".", "p").replace("-", "m")


def _plan_config(plan):
    defaults = default_plan()
    if plan is None:
        return defaults, []
    if not isinstance(plan, dict):
        return defaults, ["The campaign plan must be an object."]
    errors = ["Unknown campaign option: " + str(k) for k in plan if k not in defaults]
    merged = {**defaults, **deepcopy(plan)}
    # Frozen older plans must not silently gain newly introduced comparisons.
    if "sensor_ablations" not in plan:
        merged["sensor_ablations"] = []
    for key in ["temporal_windows", "acquisition_hz"]:
        values = merged[key]
        if not isinstance(values, list) or len(values) > 12:
            errors.append(key + " must be a list containing at most 12 prespecified values.")
            continue
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v) or v <= 0 for v in values):
            errors.append(key + " must contain finite positive numbers.")
    for key, permitted in [("feature_sets", {"combined", "acceleration", "invariant"}),
                           ("sensor_ablations", {"without_magnetometer", "without_vedba", "without_both"}),
                           ("other_policies", {"keep", "exclude"})]:
        if not isinstance(merged[key], list) or any(not isinstance(v, str) or v not in permitted for v in merged[key]):
            errors.append("Unsupported entries in " + key + ".")
    for key in ["pose_addition", "temporal_holdout", "skip_invalid", "allow_preprocessed_rate_diagnostic"]:
        if not isinstance(merged[key], bool):
            errors.append(key + " must be a boolean.")
    if not isinstance(merged["rate_filter_policy"], str) or merged["rate_filter_policy"] not in {"preserve_duration", "fixed_samples"}:
        errors.append("rate_filter_policy must be preserve_duration or fixed_samples.")
    return merged, errors


def _rate_filter(config, baseline, policy):
    target = float(config["features"]["target_hz"])
    base_features = baseline["features"]
    native_duration = int(base_features["smoothing_samples"]) / float(base_features["target_hz"])
    if policy == "preserve_duration" and target != float(base_features["target_hz"]):
        desired = native_duration * target
        low = max(1, int(np.floor(desired)))
        if low % 2 == 0:
            low = max(1, low - 1)
        high = low + 2
        # Prefer the larger odd width in an exact tie; record the actual span.
        samples = min([low, high], key=lambda n: (abs(n-desired), -n))
        config["features"]["smoothing_samples"] = samples
        config["features"]["smoothing_polyorder"] = (0 if samples == 1 else
            min(int(base_features["smoothing_polyorder"]), samples - 2))
    reconstructed = config.get("timestamp_policy") == "uniform_within_second"
    return {"policy": policy, "baseline_filter_seconds": native_duration,
        "actual_filter_seconds": None if reconstructed else config["features"]["smoothing_samples"] / target,
        "nominal_filter_seconds": config["features"]["smoothing_samples"] / target,
        "duration_basis": "nominal rate only; reconstructed spacing varies" if reconstructed else "configured uniform rate",
        "actual_filter_samples": config["features"]["smoothing_samples"],
        "actual_polyorder": config["features"]["smoothing_polyorder"],
        "filter_enabled": config["features"]["smoothing_samples"] > 1,
        "qualification": (("Odd sample counts approximate the baseline physical span. At low rates the filter can be disabled, and polynomial order can change. An identical filter response is not claimed."
            if policy == "preserve_duration" else "The sample count stays fixed, so the filter's temporal span changes with sampling rate. Rate and temporal smoothing effects are confounded.")
            + (" With uniform-within-second reconstruction, these seconds are nominal conversions only: actual sample-index filter spans vary with the observed rows per second. Rate changes are nominal row-thinning diagnostics, not measured acquisition-frequency experiments." if reconstructed else ""))}


def _count_windows(rows, config):
    """Exact eligibility count without computing or fitting signal statistics."""
    if config.get("timestamp_policy") == "uniform_within_second":
        from .features import count_reconstructed_windows
        return count_reconstructed_windows(rows, config)
    f = config["features"]
    hz, target = float(config["sampling_hz"]), float(f["target_hz"])
    factor = round(hz / target)
    length, stride = round(f["window_seconds"] * target), round(f["stride_seconds"] * target)
    raw_length = round(f["window_seconds"] * hz)
    total = 0
    for _, group in rows.sort_values(["_segment", "_ordinal"], kind="stable").groupby("_segment", sort=False):
        ordinals = group["_ordinal"].to_numpy()
        labels = group["_label"].to_numpy()
        cuts = np.r_[0, np.flatnonzero(np.diff(ordinals) != 1) + 1, len(group)]
        for left, right in zip(cuts[:-1], cuts[1:]):
            selected = np.flatnonzero(ordinals[left:right] % factor == 0)
            if len(selected) < max(length, int(f["smoothing_samples"])) or right-left < raw_length:
                continue
            starts = np.arange(0, len(selected)-length+1, stride)
            starts = selected[starts]
            starts = starts[starts + raw_length <= right-left]
            if not len(starts):
                continue
            views = np.lib.stride_tricks.sliding_window_view(labels[left:right], raw_length)[starts]
            pure = np.all(views == views[:, :1], axis=1)
            total += int(pure.sum())
            if f["transition_policy"] == "majority":
                for row in views[~pure]:
                    _, counts = np.unique(row, return_counts=True)
                    total += int((counts == counts.max()).sum() == 1)
    return total


def _test_group_signature(folds, strategy):
    group_column = "_block" if strategy == "blocked_time" else "_animal"
    return sorted(tuple(sorted(test[group_column].unique().tolist())) for _, _, test, _ in folds)


def _dimensions(scenario):
    c, f = scenario["config"], scenario["config"]["features"]
    reconstructed = c.get("timestamp_policy") == "uniform_within_second"
    return {"scenario_id": scenario["id"], "scenario_label": scenario["label"],
        "groups": ";".join(scenario["groups"]), "status": scenario["status"],
        "sampling_hz": c["sampling_hz"], "target_hz": f["target_hz"],
        "window_seconds": f["window_seconds"], "stride_seconds": f["stride_seconds"],
        "samples_per_window": None if reconstructed else round(f["window_seconds"] * float(f["target_hz"])),
        "nominal_samples_per_window": round(f["window_seconds"] * float(f["target_hz"])),
        "timestamp_policy": c.get("timestamp_policy", "exact"),
        "timing_basis": "reconstructed elapsed time; variable sample counts" if reconstructed else "configured uniform sample time",
        "feature_count": scenario.get("feature_count"),
        "smoothing_samples": f["smoothing_samples"], "smoothing_polyorder": f["smoothing_polyorder"],
        "smoothing_enabled": f["smoothing_samples"] > 1,
        "smoothing_seconds": None if reconstructed else f["smoothing_samples"] / float(f["target_hz"]),
        "nominal_smoothing_seconds": f["smoothing_samples"] / float(f["target_hz"]),
        "static_window_seconds": f["static_window_seconds"], "feature_set": f["feature_set"],
        **effective_sensor_flags(c),
        "include_pose": f["include_pose"], "transition_policy": f["transition_policy"],
        "input_stage": c["input_stage"], "other_policy": c["other_policy"],
        "validation_strategy": c["validation"]["strategy"],
        "block_seconds": c["validation"]["block_seconds"], "gap_seconds": c["validation"]["gap_seconds"],
        "trials_per_model_fold": c["tuning"]["trials"],
        "model_count": len(c["models"]), "fit_final": c["deployment"]["fit_final"],
        "errors": " | ".join(scenario.get("errors", []))}


def plan_experiments(path, base_config=None, plan=None) -> dict:
    """Validate the complete fixed campaign before any model is fitted.

    Invalid requested experiments remain visible. They block launch unless
    skip_invalid is explicitly true; the baseline itself must always be valid.
    """
    settings, errors = _plan_config(plan)
    if base_config is not None and not isinstance(base_config, dict):
        errors.append("The baseline configuration must be an object.")
        base_config = None
    base = _merge(default_config(), base_config)
    config_errors = _config_errors(base)
    errors.extend(e["message"] for e in config_errors)
    result = {"kind": "campaign", "ok": not errors, "can_run": False, "plan_id": None,
        "baseline_id": "baseline", "plan": settings, "errors": errors, "scenarios": [],
        "comparisons": [], "skipped": [], "workload": {}, "limitations": []}
    if errors:
        return _jsonable(result)
    requests = [("baseline", "Prespecified baseline", "baseline", deepcopy(base), None)]
    for window in settings["temporal_windows"]:
        c = deepcopy(base)
        c["features"].update(window_seconds=float(window), stride_seconds=float(window))
        requests.append(("window-" + _number_label(window) + "s", f"{window:g} s feature window", "windows", c, None))
    for rate in settings["acquisition_hz"]:
        c = deepcopy(base)
        c["features"]["target_hz"] = float(rate)
        filter_note = _rate_filter(c, base, settings["rate_filter_policy"])
        group = "reconstructed_rate" if base.get("timestamp_policy") == "uniform_within_second" else ("raw_acquisition" if base["input_stage"] == "raw" else "processed_rate")
        label = (f"{rate:g} nominal Hz row-thinning diagnostic" if group == "reconstructed_rate" else
                 f"{rate:g} Hz acquisition sensitivity" if group == "raw_acquisition" else f"{rate:g} Hz processed-input diagnostic")
        requests.append(("rate-" + _number_label(rate) + "hz", label, group, c, filter_note))
    for feature_set in settings["feature_sets"]:
        c = deepcopy(base); c["features"]["feature_set"] = feature_set
        requests.append(("sensors-" + feature_set, "Sensor features: " + feature_set, "sensors", c, None))
    ablations = {
        "without_magnetometer": (False, True, "Remove magnetometer; retain VeDBA"),
        "without_vedba": (True, False, "Remove VeDBA; retain magnetometer"),
        "without_both": (False, False, "Remove magnetometer and VeDBA"),
    }
    for name in settings["sensor_ablations"]:
        c = deepcopy(base)
        mag, vedba, label = ablations[name]
        c["features"].update(include_magnetometer=mag, include_vedba=vedba)
        requests.append(("ablation-" + name.replace("_", "-"), label, "sensor_ablation", c, None))
    if settings["pose_addition"]:
        c = deepcopy(base); c["features"]["include_pose"] = True
        requests.append(("pose-added", "Add sensor-frame pitch and roll", "pose", c, None))
    for policy in settings["other_policies"]:
        c = deepcopy(base); c["other_policy"] = policy
        requests.append(("other-" + policy, "Other class: " + policy, "other_policy", c, None))
    if settings["temporal_holdout"]:
        c = deepcopy(base); c["validation"]["strategy"] = "blocked_time"
        requests.append(("temporal-holdout", "Contiguous recording-block holdout", "temporal_holdout", c, None))
    source_cache, counts_cache, ready_by_key = {}, {}, {}
    signatures, folds_by_id = {}, {}
    total_trials = total_inner_fits = total_selected_fits = total_outer = 0
    source_info = None
    for requested_id, label, group, c, filter_note in requests:
        if requested_id != "baseline":
            c["deployment"]["fit_final"] = False
        issues = [e["message"] for e in _config_errors(c)]
        notes = []
        if group == "sensor_ablation":
            flags = effective_sensor_flags(base)
            if not all(flags.values()):
                issues.append("Magnetometer/VeDBA removal comparisons require a baseline containing both feature families. Enable both in the baseline (use combined or invariant representation), or deselect this comparison. Already absent predictors cannot be removed again to estimate an effect.")
            notes.append("This is a declared removal from the full baseline: magnetometer, derived VeDBA, or both. Acceleration axes, timing, holdout groups and tuning budgets remain fixed. VeDBA is an acceleration-derived representation, not an additional independent sensor.")
        if group == "processed_rate":
            if not settings["allow_preprocessed_rate_diagnostic"]:
                issues.append("Raw-acquisition sensitivity requires raw recordings. The input is preprocessed; enable the explicitly labelled processed-input diagnostic or leave this reviewer requirement pending.")
            else:
                notes.append("Diagnostic of processed inputs only: upstream high-rate processing cannot be undone. This experiment does not resolve the raw-acquisition or battery-life claim (reviewer point R07).")
        if group == "windows":
            notes.append("Window and prediction stride change together. Native metrics cover different retained windows; compare common annotated sample times separately.")
        if group in {"raw_acquisition", "processed_rate", "reconstructed_rate"}:
            notes.append(filter_note["qualification"])
            notes.append("Point subsampling occurs before new processing. Sensor firmware response, physical low-rate acquisition and battery savings are not measured.")
        if c.get("timestamp_policy") == "uniform_within_second":
            notes.append("Reconstructed within-second offsets retain repeated records. Feature windows use elapsed reconstructed time and variable row counts. Source seconds remain atomic in temporal splitting; the nominal rate does not establish measured sample spacing.")
        scenario = {"id": requested_id, "label": label, "groups": [group], "aliases": [],
            "status": "invalid" if issues else "ready", "config": c, "errors": issues, "warnings": notes,
            "filter_policy": filter_note, "workload": {}, "changes": {}}
        if not issues:
            # Loading depends on which sensor axes are used, not on the window
            # or rate. Keep raw metadata once per sensor requirement.
            cache_key = effective_sensor_flags(c)["include_magnetometer"]
            if cache_key not in source_cache:
                loader_config = deepcopy(c)
                loader_config["other_policy"] = "keep"
                source_cache[cache_key] = _prepare(path, loader_config)
            frame, audit = source_cache[cache_key]
            source_info = source_info or audit.get("file_info")
            if not audit["ok"]:
                issues.extend(e["message"] for e in audit["errors"])
            else:
                c["columns"] = deepcopy(audit["config"]["columns"])
                key = _evaluation_key(c)
                if key in ready_by_key:
                    existing = ready_by_key[key]
                    existing["aliases"].append({"requested_id": requested_id, "label": label, "group": group})
                    if group not in existing["groups"]:
                        existing["groups"].append(group)
                    existing["warnings"].extend(n for n in notes if n not in existing["warnings"])
                    continue
                rows = _eligible(frame, c)
                if rows["_label"].nunique() < 2:
                    issues.append("The proposed label policy leaves fewer than two modelled classes.")
                else:
                    try:
                        outer = _folds(rows, c)
                        count_key = lambda part: (hashlib.sha256(np.sort(part["_row_id"].to_numpy(dtype=np.int64)).tobytes()).hexdigest(),
                            c["sampling_hz"], c["features"]["target_hz"], c["features"]["window_seconds"],
                            c["features"]["stride_seconds"], c["features"]["smoothing_samples"], c["features"]["transition_policy"])
                        def retained(part):
                            cache = count_key(part)
                            if cache not in counts_cache:
                                counts_cache[cache] = _count_windows(part, c)
                            return counts_cache[cache]
                        n_inner = 0
                        planned_folds = []
                        for item in outer:
                            fold, train, test, embargo = item
                            train_count, test_count = retained(train), retained(test)
                            if not train_count or not test_count:
                                raise DatasetValidationError(f"Outer fold {fold} has no retained training/test windows under this configuration.")
                            inner = _folds(train, c, inner=True)
                            n_inner += len(inner)
                            for inner_fold, aa, bb, _ in inner:
                                if not retained(aa) or not retained(bb):
                                    raise DatasetValidationError(f"Outer fold {fold}, inner fold {inner_fold} has no retained windows.")
                            group_column = "_block" if c["validation"]["strategy"] == "blocked_time" else "_animal"
                            test_groups = sorted(test[group_column].unique().tolist())
                            planned_folds.append({**_fold_summary(item, c), "train_windows": train_count, "test_windows": test_count,
                                "inner_folds": len(inner), "test_groups": test_groups, "test_group_hash": _fingerprint(test_groups)})
                        signature = _test_group_signature(outer, c["validation"]["strategy"])
                        if requested_id != "baseline" and group != "temporal_holdout" and "baseline" in signatures and signature != signatures["baseline"]:
                            raise DatasetValidationError("This configuration changes the outer test-group assignments. Use leave-one-animal-out with retained data for every animal to obtain a matched comparison; no unmatched comparison is silently substituted.")
                        signatures[requested_id], folds_by_id[requested_id] = signature, planned_folds
                        models, trials = len(c["models"]), int(c["tuning"]["trials"])
                        final_inner = len(_folds(rows, c, inner=True)) if c["deployment"]["fit_final"] else 0
                        optuna_trials = models * trials * (len(outer) + bool(final_inner))
                        inner_fits = models * trials * (n_inner + final_inner)
                        selected_fits = models * (len(outer) + bool(final_inner))
                        scenario["workload"] = {"outer_folds": len(outer), "optimisation_trials": optuna_trials,
                            "inner_fits_estimate": inner_fits, "selected_model_fits": selected_fits,
                            "model_fits": inner_fits + selected_fits,
                            "retained_outer_test_windows": sum(v["test_windows"] for v in planned_folds)}
                        scenario["folds"] = planned_folds
                        scenario["feature_count"] = len(feature_spec(c))
                        total_trials += optuna_trials; total_inner_fits += inner_fits
                        total_selected_fits += selected_fits; total_outer += len(outer)
                        ready_by_key[key] = scenario
                    except (DatasetValidationError, ValueError) as exc:
                        issues.append(str(exc))
        scenario["status"] = "invalid" if issues else "ready"
        if requested_id != "baseline":
            for section in ["features", "validation", "deployment"]:
                for key, value in c[section].items():
                    if value != base[section].get(key):
                        scenario["changes"][section + "." + key] = {"before": base[section].get(key), "after": value}
            if c["other_policy"] != base["other_policy"]:
                scenario["changes"]["other_policy"] = {"before": base["other_policy"], "after": c["other_policy"]}
        result["scenarios"].append(scenario)
    ready = [s for s in result["scenarios"] if s["status"] == "ready"]
    invalid = [s for s in result["scenarios"] if s["status"] == "invalid"]
    if len(result["scenarios"]) > 32:
        errors.append("A campaign is limited to 32 unique scenarios; reduce the prespecified lists.")
    for scenario in ready:
        if scenario["id"] == "baseline":
            continue
        temporal = "temporal_holdout" in scenario["groups"]
        result["comparisons"].append({"id": "baseline-vs-" + scenario["id"], "baseline_id": "baseline",
            "scenario_id": scenario["id"], "family": scenario["groups"][0],
            "paired_eligible": not temporal, "same_test_groups": not temporal,
            "comparison_scope": "Different prediction target: new time blocks versus the baseline holdout design; descriptive sensitivity only."
                if temporal else "Matched outer test groups; compare native windows and the intersection of original annotated sample times."})
    result.update(source=source_info, ok=not errors,
        can_run=not errors and any(s["id"] == "baseline" for s in ready) and (not invalid or settings["skip_invalid"]),
        skipped=[{"id": s["id"], "label": s["label"], "reasons": s["errors"]} for s in invalid] if settings["skip_invalid"] else [],
        workload={"requested_scenarios": len(requests), "runs": len(ready), "invalid_scenarios": len(invalid),
            "reused_requests": len(requests)-len(result["scenarios"]), "outer_folds": total_outer,
            "optimisation_trials": total_trials, "inner_fits_estimate": total_inner_fits,
            "selected_model_fits": total_selected_fits, "model_fits": total_inner_fits+total_selected_fits,
            "parallel_scenarios": 1, "duration_estimate": None})
    if source_info:
        result["plan_id"] = _fingerprint({"source_sha256": source_info["sha256"], "config": base, "plan": settings})
    result["limitations"] = [
        "The plan is fixed before model fitting. Scenario results are sensitivity analyses, not an automatic selection or confirmation of the best outer-test configuration.",
        "Temporal, rate, representation and pose variants change one declared setting around the baseline. The explicit magnetometer/VeDBA ablations additionally include removal of both families, forming the four prespecified sensor combinations. This is not a Cartesian grid of all settings; equivalent evaluations reuse one run.",
        "Magnetometer/VeDBA ablations keep the acceleration representation, temporal support, holdout groups and tuning budgets fixed. Removing VeDBA tests a derived feature family, not removal of independent acceleration information.",
        "The temporal block length is a prespecified interval (15 seconds by default), not an observed biological bout boundary. Separate gaps and partition-local processing prevent shared processing across held-out boundaries, but do not certify independence of neighboring behaviors.",
        "Only the prespecified baseline can receive an optional final all-data deployment fit; variant fits are used for evaluation only.",
        "Window changes also change stride and potentially retained labels and class balance. Native window metrics and common annotated-time metrics answer different questions.",
        "Common support means original annotated sample times with a retained held-out prediction from both configurations; it does not imply equal sensor/filter support.",
        "Common-support estimates weight observed time (native samples). Resampling units are animals, never the repeated sample times or cross-validation folds.",
        "Conditional bootstrap intervals keep the fitted models fixed, omit retraining uncertainty, and are unstable with few animals. They are not population-level or multiple-comparison-adjusted claims.",
        "Raw acquisition provenance is required for the acquisition-rate family. An explicitly permitted processed-input rate diagnostic cannot resolve the raw-acquisition or battery-life claims.",
        "A point-decimation experiment does not recreate sensor firmware filtering, aliasing or device power consumption. Actual filtering durations are recorded for each rate."]
    if base.get("timestamp_policy") == "uniform_within_second":
        result["limitations"] = [
            "Common support uses original source rows at author-reconstructed time coordinates. Per-row duration weights are recorded; resampling units are whole animals."
            if value.startswith("Common-support estimates weight observed time") else
            "Nominal point thinning cannot recreate device filtering, aliasing or physical power consumption. Physical filter spans vary with reconstructed sample counts."
            if value.startswith("A point-decimation experiment") else value
            for value in result["limitations"]]
        result["limitations"].extend([
            "The author-authorized timeline distributes each source second's n rows at offsets k/n in original source order. Repetitions and conflicting labels are retained and flagged by original CSV line; physical subsecond ordering and synchronization are not recovered.",
            "Common-time metrics weight each retained original row by 1/n second under this reconstruction, so overlapping or denser exported seconds do not receive extra duration solely because they contain more rows. This remains an assumed within-second allocation, not measured observation duration.",
            "Nominal acquisition-rate settings define row-thinning ratios. They do not establish physical Hz or constant smoothing duration for a reconstructed irregular stream."])
    return _jsonable(result)


def _scores_from_matrices(matrices):
    """Vectorised confusion-based metrics, including null absent-class scores."""
    matrix = np.asarray(matrices, dtype=float)
    true = matrix.sum(axis=-1)
    called = matrix.sum(axis=-2)
    tp = np.diagonal(matrix, axis1=-2, axis2=-1)
    n = true.sum(axis=-1)
    correct = tp.sum(axis=-1)
    divide = lambda a, b: np.divide(a, b, out=np.full(np.broadcast_shapes(np.shape(a), np.shape(b)), np.nan), where=b != 0)
    precision = divide(tp, called)
    precision = np.where(true > 0, precision, np.nan)
    recall = divide(tp, true)
    f1 = np.where(true > 0, divide(2*tp, true+called), np.nan)
    macro = divide(np.nansum(f1, axis=-1), (true > 0).sum(axis=-1))
    accuracy = divide(correct, n)
    cross = (true * called).sum(axis=-1)
    mcc_den = np.sqrt(np.maximum(0, (n*n-(true*true).sum(axis=-1)) * (n*n-(called*called).sum(axis=-1))))
    mcc = np.where(mcc_den > 0, divide(n*correct-cross, mcc_den), 0.0)
    expected = divide(cross, n*n)
    kappa = divide(accuracy-expected, 1-expected)
    return {"accuracy": accuracy, "macro_f1": macro, "mcc": mcc, "kappa": kappa,
            "precision": precision, "recall": recall, "f1": f1, "support": true,
            "predicted_support": called, "true_positives": tp}


def _finite(value):
    return float(value) if np.isfinite(value) else None


def _interval(values):
    values = np.asarray(values, dtype=float)
    valid = values[np.isfinite(values)]
    return {"lower": float(np.quantile(valid, .025)) if len(valid) else None,
            "upper": float(np.quantile(valid, .975)) if len(valid) else None,
            "valid_bootstrap_draws": len(valid)}


def _project_predictions(raw, table, scenario):
    """Map held-out windows to their original raw rows, without interpolation.

    A prediction labels its physical, non-overlapping feature window. Its
    ground truth for common-time evaluation is the original row annotation,
    not the window's majority label. Filter context is deliberately distinct.
    """
    count = len(raw)
    position_for_id = np.empty(count, dtype=np.int64)
    position_for_id[raw["_row_id"].to_numpy(dtype=np.int64)] = np.arange(count)
    starts = pd.to_numeric(table["raw_start_row"], errors="raise").to_numpy(dtype=np.int64)
    ends = pd.to_numeric(table["raw_end_row"], errors="raise").to_numpy(dtype=np.int64)
    if len(starts) and (starts.min() < 0 or ends.min() < 0 or starts.max() >= count or ends.max() >= count):
        raise ValueError("A prediction references a raw-row ID outside the frozen input.")
    first, last = position_for_id[starts], position_for_id[ends]
    row_to_window = np.full(count, -1, dtype=np.int64)
    segment = raw["_segment"].to_numpy()
    reconstructed = scenario["config"].get("timestamp_policy") == "uniform_within_second"
    if reconstructed:
        required = {"raw_samples_per_window", "window_start_ns", "window_end_ns"}
        if not required.issubset(table.columns):
            raise ValueError("Reconstructed-time predictions need actual raw sample counts and elapsed-time window bounds.")
        expected = pd.to_numeric(table["raw_samples_per_window"], errors="raise").to_numpy(dtype=np.int64)
        window_starts = pd.to_numeric(table["window_start_ns"], errors="raise").to_numpy(dtype=np.int64)
        window_ends = pd.to_numeric(table["window_end_ns"], errors="raise").to_numpy(dtype=np.int64)
        time_ns = raw["_time_ns"].to_numpy(dtype=np.int64)
    else:
        expected = np.rint(pd.to_numeric(table["window_seconds"], errors="raise").to_numpy() * float(scenario["config"]["sampling_hz"])).astype(int)
    for i, (a, b) in enumerate(zip(first, last)):
        if b < a or b-a+1 != expected[i] or segment[a] != segment[b]:
            raise ValueError("A prediction window is inconsistent with the original contiguous sample support.")
        if reconstructed and (window_ends[i] <= window_starts[i] or time_ns[a] < window_starts[i] or time_ns[b] >= window_ends[i]):
            raise ValueError("A prediction's reconstructed rows fall outside its recorded elapsed-time window.")
        if np.any(row_to_window[a:b+1] != -1):
            raise ValueError("Overlapping held-out windows would duplicate common-time support; refusing the comparison.")
        row_to_window[a:b+1] = i
    fold_tokens = {int(item["fold"]): item["test_group_hash"] for item in scenario["folds"]}
    window_groups = np.array([fold_tokens[int(f)] for f in table["fold"]], dtype=object)
    return {"row_to_window": row_to_window, "prediction": table["prediction"].astype(str).to_numpy(),
            "window_group": window_groups, "table": table}


def _cluster_matrices(raw, positions, predicted, classes, animals, weights=None):
    truth = pd.Categorical(raw.iloc[positions]["_label"], categories=classes).codes.astype(np.int64)
    guess = pd.Categorical(predicted, categories=classes).codes.astype(np.int64)
    animal = pd.Categorical(raw.iloc[positions]["_animal"], categories=animals).codes.astype(np.int64)
    if np.any(truth < 0) or np.any(guess < 0) or np.any(animal < 0):
        raise ValueError("Unknown class/animal while constructing common-support confusion tensors.")
    k = len(classes)
    return np.bincount(animal*k*k + truth*k + guess, weights=weights,
                       minlength=len(animals)*k*k).reshape(len(animals), k, k)


def _sample_seconds(raw, config):
    if config.get("timestamp_policy") == "uniform_within_second":
        if "_sample_duration_seconds" not in raw:
            raise ValueError("The reconstructed source is missing per-row duration weights.")
        values = raw["_sample_duration_seconds"].to_numpy(dtype=float)
        if not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError("Reconstructed row durations must be finite and positive.")
        return values
    return np.full(len(raw), 1.0 / float(config["sampling_hz"]))


def _common_comparison(raw, baseline, candidate, baseline_projection, candidate_projection, comparison, model, repeats, seed):
    left, right = baseline_projection, candidate_projection
    a, b = left["row_to_window"], right["row_to_window"]
    covered_a, covered_b = a >= 0, b >= 0
    common = covered_a & covered_b
    positions = np.flatnonzero(common)
    hz = float(baseline["config"]["sampling_hz"])
    durations = _sample_seconds(raw, baseline["config"])
    reconstructed = baseline["config"].get("timestamp_policy") == "uniform_within_second"
    duration_basis = "author-authorized within-second weights of 1/n second per source row" if reconstructed else "sample count divided by configured uniform rate"
    common_seconds = float(durations[positions].sum())
    common_ids = np.sort(raw.iloc[positions]["_row_id"].to_numpy(dtype=np.int64))
    fields = {"comparison_id": comparison["id"], "baseline_id": baseline["id"], "scenario_id": candidate["id"],
              "family": comparison["family"], "model": model}
    support = {**fields, "source_samples": len(raw), "baseline_samples": int(covered_a.sum()),
        "scenario_samples": int(covered_b.sum()), "common_samples": len(positions),
        "baseline_only_samples": int((covered_a & ~covered_b).sum()), "scenario_only_samples": int((covered_b & ~covered_a).sum()),
        "common_seconds": common_seconds, "native_sampling_hz": None if reconstructed else hz,
        "configured_nominal_hz": hz, "duration_basis": duration_basis,
        "common_fraction_of_baseline": len(positions)/covered_a.sum() if covered_a.any() else None,
        "common_fraction_of_scenario": len(positions)/covered_b.sum() if covered_b.any() else None,
        "common_raw_row_sha256": hashlib.sha256(common_ids.tobytes()).hexdigest(),
        "paired_eligible": comparison["paired_eligible"], "same_test_groups": None,
        "common_animals": int(raw.iloc[positions]["_animal"].nunique()),
        "comparison_scope": comparison["comparison_scope"]}
    output = {"support": support, "metrics": [], "class_metrics": [], "animal_metrics": [],
              "paired_effects": [], "paired_class_effects": [], "class_support": [], "status": "completed"}
    for label in sorted(raw["_label"].unique().tolist()):
        mask = raw["_label"].to_numpy() == label
        output["class_support"].append({**fields, "class": label,
            "baseline_samples": int((covered_a & mask).sum()), "scenario_samples": int((covered_b & mask).sum()),
            "common_samples": int((common & mask).sum()), "common_seconds": float(durations[common & mask].sum()),
            "duration_basis": duration_basis})
    if not len(positions):
        output["status"] = "no_common_support"
        support["comparison_scope"] += " No common retained prediction times are available."
        return output
    matched = np.array_equal(left["window_group"][a[positions]], right["window_group"][b[positions]])
    support["same_test_groups"] = matched
    if comparison["paired_eligible"] and not matched:
        raise ValueError("The supposedly matched configurations have different outer holdout groups on common rows.")
    pred_a, pred_b = left["prediction"][a[positions]], right["prediction"][b[positions]]
    classes = sorted(set(raw.iloc[positions]["_label"]) | set(pred_a) | set(pred_b))
    animals = sorted(raw.iloc[positions]["_animal"].unique().tolist())
    weights = durations[positions] if reconstructed else None
    tensor_a = _cluster_matrices(raw, positions, pred_a, classes, animals, weights=weights)
    tensor_b = _cluster_matrices(raw, positions, pred_b, classes, animals, weights=weights)
    stats_a, stats_b = _scores_from_matrices(tensor_a.sum(axis=0)), _scores_from_matrices(tensor_b.sum(axis=0))
    truth_part = raw.iloc[positions]
    for side, scenario, tensor, stats in [("baseline", baseline, tensor_a, stats_a), ("scenario", candidate, tensor_b, stats_b)]:
        output["metrics"].append({**fields, "side": side, "evaluated_scenario_id": scenario["id"],
            "scenario_label": scenario["label"], "n_samples": len(positions), "seconds": common_seconds,
            "n_animals": len(animals), **{key: _finite(stats[key]) for key in ["accuracy", "macro_f1", "mcc", "kappa"]},
            "duration_basis": duration_basis,
            "metric_scope": (("Reconstructed time-weighted original annotations (1/n second per source row)" if reconstructed else "Original annotated sample times")
                + " on the pairwise common support; probability-based AUC/AP remain in native-window tables.")})
        for i, label in enumerate(classes):
            mask = truth_part["_label"] == label
            output["class_metrics"].append({**fields, "side": side, "evaluated_scenario_id": scenario["id"],
                "class": label, "support_samples": int(mask.sum()), "support_seconds": float(durations[positions][mask.to_numpy()].sum()),
                "animals": int(truth_part.loc[mask, "_animal"].nunique()), "annotation_runs": int(truth_part.loc[mask, "_bout"].nunique()),
                **{key: _finite(stats[key][i]) for key in ["precision", "recall", "f1"]}})
        individual_stats = _scores_from_matrices(tensor)
        for i, animal in enumerate(animals):
            output["animal_metrics"].append({**fields, "side": side, "evaluated_scenario_id": scenario["id"],
                "animal_id": animal, "n_samples": int((truth_part["_animal"] == animal).sum()),
                "seconds": float(durations[positions][(truth_part["_animal"] == animal).to_numpy()].sum()),
                **{key: _finite(individual_stats[key][i]) for key in ["accuracy", "macro_f1", "mcc", "kappa"]}})
    if not comparison["paired_eligible"]:
        return output
    draw_a = draw_b = None
    if len(animals) >= 2 and repeats >= 2:
        rng = np.random.default_rng(seed)
        weights = rng.multinomial(len(animals), np.full(len(animals), 1/len(animals)), size=int(repeats))
        draw_a = _scores_from_matrices(np.einsum("ba,aij->bij", weights, tensor_a))
        draw_b = _scores_from_matrices(np.einsum("ba,aij->bij", weights, tensor_b))
    scope = "Scenario minus baseline on matched original sample times; whole-animal percentile bootstrap conditional on fixed OOF predictions, without retraining or multiple-comparison adjustment."
    if reconstructed:
        scope += " Metrics use reconstructed 1/n-second duration weights, not uniform per-row weights or measured sample times."
    for metric in ["accuracy", "macro_f1", "mcc", "kappa"]:
        delta = _finite(stats_b[metric]-stats_a[metric])
        interval = _interval(draw_b[metric]-draw_a[metric]) if draw_a is not None else {"lower": None, "upper": None, "valid_bootstrap_draws": 0}
        output["paired_effects"].append({**fields, "metric": metric, "estimate": delta, **interval,
            "estimate_percentage_points": delta*100 if metric == "accuracy" and delta is not None else None,
            "n_animals": len(animals), "common_samples": len(positions), "bootstrap_repeats": repeats,
            "interval_level": .95, "scope": scope})
    for i, label in enumerate(classes):
        for metric in ["precision", "recall", "f1"]:
            delta = _finite(stats_b[metric][i]-stats_a[metric][i])
            interval = _interval(draw_b[metric][:, i]-draw_a[metric][:, i]) if draw_a is not None else {"lower": None, "upper": None, "valid_bootstrap_draws": 0}
            output["paired_class_effects"].append({**fields, "class": label, "metric": metric,
                "estimate": delta, **interval, "support_samples": int((truth_part["_label"] == label).sum()),
                "bootstrap_repeats": repeats, "scope": scope + " Draws where either class metric is undefined are excluded and counted explicitly."})
    return output


def _table(path, rows, empty_columns):
    pd.DataFrame(rows, columns=None if rows else empty_columns).to_csv(path, index=False)


def _load_predictions(folder):
    table = pd.read_csv(Path(folder)/"predictions_oof.csv", dtype={"animal_id": str, "session_id": str,
        "label": str, "prediction": str, "model": str}, keep_default_na=False)
    return {str(name): group.reset_index(drop=True) for name, group in table.groupby("model", sort=False)}


def run_campaign(path, config, plan, outdir, progress: Callable | None = None,
                 cancelled: Callable | None = None, report_callback: Callable | None = None) -> dict:
    """Execute the fixed plan and produce reproducible comparison tables.

    Callback signature: report_callback(scenario_result, scenario_config,
    scenario_output_dir). An optional returned publication manifest is stored
    on the scenario. Partial scenario statuses are saved before propagating a
    failure or cancellation. There is no silent omission or automatic retry.
    """
    started = time.perf_counter()
    destination = Path(outdir)
    destination.mkdir(parents=True, exist_ok=True)
    if (destination/"experiment_plan.json").exists() or (destination/"scenarios").exists():
        raise ValueError("Campaign output already exists. Use a fresh directory to preserve the previous run.")
    def check():
        if cancelled and cancelled():
            raise ValidationCancelled("Campaign cancelled; partial scenario outputs and statuses are retained.")
    def emit(stage, message, completed=0, total=1, **details):
        check()
        if progress:
            progress({"stage": stage, "message": message, "completed": completed, "total": total, **details})
    emit("campaign_plan", "Checking every requested configuration, group split and retained-window count before fitting")
    experiment_plan = plan_experiments(path, config, plan)
    _write_json(destination/"experiment_plan.json", experiment_plan)
    _table(destination/"configuration_matrix.csv", [_dimensions(s) for s in experiment_plan["scenarios"]], ["scenario_id", "status"])
    _write_json(destination/"planned_comparisons.json", experiment_plan["comparisons"])
    if not experiment_plan["can_run"]:
        reasons = list(experiment_plan["errors"])
        reasons.extend(s["id"] + ": " + "; ".join(s["errors"]) for s in experiment_plan["scenarios"] if s["status"] == "invalid")
        raise DatasetValidationError("Campaign preflight failed. " + " | ".join(reasons), experiment_plan)
    scenarios = deepcopy(experiment_plan["scenarios"])
    for item in scenarios:
        item["status"] = "pending" if item["status"] == "ready" else "skipped"
        item["artifacts_path"] = "scenarios/" + item["id"]
        item["relative_dir"] = item["artifacts_path"]
    result = {"kind": "campaign", "status": "running", "plan_id": experiment_plan["plan_id"],
        "baseline_id": experiment_plan["baseline_id"], "plan": experiment_plan["plan"],
        "workload": experiment_plan["workload"], "scenarios": scenarios, "comparisons": [],
        "source": experiment_plan["source"], "limitations": experiment_plan["limitations"], "artifacts": []}
    _write_json(destination/"campaign_report.json", result)
    active = None
    try:
        runnable = [item for item in scenarios if item["status"] == "pending"]
        for index, item in enumerate(runnable):
            check()
            active = item
            item["status"] = "running"
            _write_json(destination/"campaign_report.json", result)
            local_fraction = 0.0
            def scenario_progress(update):
                nonlocal local_fraction
                total = max(1, float(update.get("total", 1)))
                fraction = float(update.get("completed", 0))/total
                local_fraction = max(local_fraction, min(.98, fraction))
                emit("campaign_scenario_" + str(update.get("stage", "running")),
                    f"Scenario {index+1}/{len(runnable)} · {item['label']} · {update.get('message', '')}",
                    index + local_fraction, len(runnable), scenario_id=item["id"],
                    scenario_index=index+1, scenario_total=len(runnable),
                    scenario_progress=update)
            folder = destination/item["artifacts_path"]
            scenario_result = run_validation(path, item["config"], folder,
                progress=scenario_progress, cancelled=cancelled)
            if scenario_result.get("status") != "completed":
                raise RuntimeError("A scenario did not complete all requested models and folds.")
            if scenario_result["summary"]["input_sha256"] != experiment_plan["source"]["sha256"]:
                raise RuntimeError("The dataset changed after the campaign was planned; refusing mixed-input comparisons.")
            planned = {int(f["fold"]): f for f in item["folds"]}
            for fold in scenario_result["folds"]:
                original = planned[int(fold["fold"])]
                if fold["train_row_hash"] != original["train_row_hash"] or fold["test_row_hash"] != original["test_row_hash"]:
                    raise RuntimeError("Executed raw splits differ from the frozen campaign plan.")
            item.update(status="completed", result=scenario_result, summary=scenario_result["summary"],
                        metrics=scenario_result["metrics"])
            if report_callback is not None:
                publication = report_callback(scenario_result, item["config"], folder)
                if publication is not None:
                    item["publication"] = publication
            _write_json(destination/"campaign_report.json", result)
            emit("campaign_scenario_complete", f"Completed {item['label']}", index+1, len(runnable), scenario_id=item["id"])
        active = None
        emit("campaign_comparisons", "Calculating retained coverage and matched annotated-time comparisons")
        by_id = {item["id"]: item for item in scenarios}
        baseline = by_id[result["baseline_id"]]
        raw, audit = _prepare(path, baseline["config"])
        if not audit["ok"] or audit["file_info"]["sha256"] != experiment_plan["source"]["sha256"]:
            raise RuntimeError("The frozen dataset could not be verified for common-time comparisons.")
        native_metrics, native_classes, native_animals, timing_rows, coverage_rows = [], [], [], [], []
        baseline_predictions = _load_predictions(destination/baseline["artifacts_path"])
        baseline_projections = {name: _project_predictions(raw, table, baseline) for name, table in baseline_predictions.items()}
        support_rows, common_metrics, common_classes, common_animals, effects, class_effects, class_support = [], [], [], [], [], [], []
        planned_comparisons = {item["scenario_id"]: item for item in experiment_plan["comparisons"]}
        for index, item in enumerate(runnable):
            check()
            dimensions = _dimensions(item)
            stored = item["result"]
            predictions = baseline_predictions if item["id"] == baseline["id"] else _load_predictions(destination/item["artifacts_path"])
            eligible_count = len(_eligible(raw, item["config"]))
            for name, records in stored["metrics"].items():
                pooled = records["pooled"]
                intervals = records["bootstrap"].get("intervals", {})
                native = {**dimensions, "model": name, "n_windows": pooled["n_windows"],
                    "n_animals": len(records["per_animal"]),
                    **{key: pooled.get(key) for key in ["accuracy", "macro_f1", "mcc", "kappa", "auc_ovr_macro", "average_precision_macro"]},
                    "metric_scope": "Native retained feature windows; coverage and class distributions can differ by scenario."}
                for key in ["accuracy", "macro_f1"]:
                    native[key + "_ci_lower"] = intervals.get(key, {}).get("lower")
                    native[key + "_ci_upper"] = intervals.get(key, {}).get("upper")
                native_metrics.append(native)
                for row in pooled["per_class"]:
                    native_classes.append({**dimensions, "model": name, **row,
                        "class": row["label"], "support_seconds": row["support"]*float(item["config"]["features"]["window_seconds"]),
                        "metric_scope": "Native-window class labels and support; annotation-run counts do not establish independent bouts."})
                for row in records["per_animal"]:
                    native_animals.append({**dimensions, "model": name, "animal_id": row["animal_id"],
                        **{key: row.get(key) for key in ["n_windows", "accuracy", "macro_f1", "mcc", "kappa", "auc_ovr_macro", "average_precision_macro"]}})
                projection = baseline_projections[name] if item["id"] == baseline["id"] else _project_predictions(raw, predictions[name], item)
                retained = int((projection["row_to_window"] >= 0).sum())
                coverage_rows.append({**dimensions, "model": name, "source_samples": len(raw), "eligible_samples": eligible_count,
                    "covered_samples": retained, "covered_seconds": float(_sample_seconds(raw, item["config"])[projection["row_to_window"] >= 0].sum()),
                    "duration_basis": "reconstructed 1/n-second source-row weights" if item["config"].get("timestamp_policy") == "uniform_within_second" else "sample count / configured rate",
                    "fraction_of_eligible": retained/eligible_count if eligible_count else None,
                    "fraction_of_source": retained/len(raw), "heldout_windows": len(predictions[name])})
                if item["id"] in planned_comparisons:
                    comparison = planned_comparisons[item["id"]]
                    matched = _common_comparison(raw, baseline, item, baseline_projections[name], projection,
                        comparison, name, int(config.get("uncertainty", {}).get("bootstrap_repeats", 1000)),
                        int(item["config"]["validation"]["seed"]))
                    support_rows.append(matched["support"])
                    common_metrics.extend(matched["metrics"]); common_classes.extend(matched["class_metrics"])
                    common_animals.extend(matched["animal_metrics"]); effects.extend(matched["paired_effects"])
                    class_effects.extend(matched["paired_class_effects"]); class_support.extend(matched["class_support"])
                    result["comparisons"].append({**comparison, "model": name, "status": matched["status"],
                        "support": matched["support"], "paired_effects": matched["paired_effects"]})
            for row in stored["runtime"]:
                timing_rows.append({**dimensions, **row, "phase": "deployment" if str(row["fold"]) == "final" else "evaluation",
                    "timing_scope": "Preprocessing is shared between model rows in each scenario/fold. One measured run, not repeated timing uncertainty."})
            emit("campaign_comparisons", f"Coverage and comparisons ready for {item['label']}", index+1, len(runnable))
        _table(destination/"scenario_metrics.csv", native_metrics, ["scenario_id", "model", "accuracy", "macro_f1"])
        _table(destination/"scenario_class_metrics.csv", native_classes, ["scenario_id", "model", "class", "support", "precision", "recall", "f1"])
        _table(destination/"scenario_animal_metrics.csv", native_animals, ["scenario_id", "model", "animal_id", "accuracy", "macro_f1"])
        _table(destination/"scenario_coverage.csv", coverage_rows, ["scenario_id", "model", "covered_samples", "covered_seconds", "fraction_of_source"])
        _table(destination/"campaign_timings.csv", timing_rows, ["scenario_id", "model", "fold", "phase", "fit_seconds", "inference_seconds"])
        _table(destination/"support_comparisons.csv", support_rows, ["comparison_id", "scenario_id", "model", "common_samples", "common_seconds", "same_test_groups"])
        _table(destination/"common_support_metrics.csv", common_metrics, ["comparison_id", "scenario_id", "evaluated_scenario_id", "model", "side", "accuracy", "macro_f1", "mcc", "kappa"])
        _table(destination/"common_support_class_metrics.csv", common_classes, ["comparison_id", "scenario_id", "model", "side", "class", "support_samples", "precision", "recall", "f1"])
        _table(destination/"common_support_animal_metrics.csv", common_animals, ["comparison_id", "scenario_id", "model", "side", "animal_id", "accuracy", "macro_f1"])
        _table(destination/"paired_effects.csv", effects, ["comparison_id", "scenario_id", "model", "metric", "estimate", "lower", "upper", "valid_bootstrap_draws"])
        _table(destination/"paired_class_effects.csv", class_effects, ["comparison_id", "scenario_id", "model", "class", "metric", "estimate", "lower", "upper", "valid_bootstrap_draws"])
        _table(destination/"common_support_class_coverage.csv", class_support, ["comparison_id", "scenario_id", "model", "class", "baseline_samples", "scenario_samples", "common_samples", "common_seconds"])
        _write_json(destination/"comparison_manifest.json", {"plan_id": result["plan_id"],
            "input_sha256": experiment_plan["source"]["sha256"], "baseline_id": result["baseline_id"],
            "comparisons": result["comparisons"], "prediction_projection": {
                "rule": "Each non-overlapping held-out prediction is assigned to its original raw rows from raw_start_row through raw_end_row in canonical animal/session/time order, never numeric CSV-row order. Only rows covered by both predictions enter a paired comparison.",
                "ground_truth": "The original source-row annotation at each common row, not the window-majority annotation.",
                "weight": ("Each original source row receives 1/n second where n is its animal/session/source-second count under the authorized reconstruction; whole animals are uncertainty clusters. Repeated rows remain represented and their source lines are audited."
                    if config.get("timestamp_policy") == "uniform_within_second" else "One native sample per time point at the fixed acquisition frequency; animal clusters for uncertainty."),
                "probabilities": "Common-support tables use confusion-based metrics. ROC AUC and average precision remain in the native-window tables, where the model probabilities were evaluated.",
                "inference": "Scenario minus baseline; no winner selection, p value or multiple-comparison-adjusted significance claim."},
            "limitations": result["limitations"]})
        result.update(status="completed", summary={"scenarios_completed": len(runnable),
            "scenarios_skipped": len(scenarios)-len(runnable), "comparisons_completed": len(result["comparisons"]),
            "elapsed_seconds": time.perf_counter()-started, "baseline_id": result["baseline_id"],
            "input_sha256": experiment_plan["source"]["sha256"],
            "optimisation_trials_planned": experiment_plan["workload"]["optimisation_trials"],
            "model_fits_planned": experiment_plan["workload"]["model_fits"], "selected_winner": None})
        result["baseline_result"] = baseline["result"]
        result["artifacts"] = [{"filename": str(p.relative_to(destination)), "label": p.name,
            "size_bytes": p.stat().st_size, "sha256": _sha(p)} for p in sorted(destination.rglob("*"))
            if p.is_file() and p.name != "campaign_report.json"]
        _write_json(destination/"campaign_report.json", result)
        emit("campaign_completed", "Prespecified scenarios and common-time comparisons are complete", 1, 1)
        return _jsonable(result)
    except Exception as exc:
        is_cancelled = isinstance(exc, ValidationCancelled) or bool(cancelled and cancelled())
        result["status"] = "cancelled" if is_cancelled else "failed"
        result["error"] = str(exc)
        result["elapsed_seconds"] = time.perf_counter()-started
        if active is not None and active["status"] == "running":
            active["status"] = "cancelled" if is_cancelled else "failed"
            active["error"] = str(exc)
        for item in scenarios:
            if item["status"] == "pending":
                item["status"] = "not_run"
        _write_json(destination/"campaign_report.json", result)
        raise



