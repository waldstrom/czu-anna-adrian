"""Partition-local signal processing. Metadata and annotations never enter X.

This module accepts an already partitioned canonical raw-row table. It splits it
again at every missing ordinal, animal/session boundary and recording gap. Thus
even an inner-validation partition cannot borrow signal from its complement.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
import json
import warnings
from typing import Callable

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.signal import savgol_filter
from scipy.stats import skew, kurtosis

from .multitemporal_features import (build_context_features, context_config_errors,
                                    context_diagnostics, context_feature_spec, context_widths,
                                    context_width_text)
from .motion_features import motion_feature_spec, build_motion_features
from .feature_parallel import bounded_map, feature_budgets


@dataclass
class FeatureBatch:
    X: pd.DataFrame
    y: np.ndarray
    meta: pd.DataFrame
    diagnostics: dict


def combine_batches(batches, config):
    # Never expose mutable cache entries, even for one-animal outer tests.
    if len(batches) == 1:
        return deepcopy(batches[0])
    used = [b for b in batches if len(b.y)] or [batches[0]]
    X = pd.concat([b.X for b in used], ignore_index=True)
    meta = pd.concat([b.meta for b in used], ignore_index=True)
    y = np.concatenate([b.y for b in used])
    diagnostics = deepcopy(batches[0].diagnostics)
    for key in ("raw_rows", "windows", "transition_windows_dropped", "tie_windows_dropped",
                "short_runs", "runs", "empty_time_windows_dropped", "unlabelled_windows_dropped",
                "nan_features", "augmented_training_windows"):
        diagnostics[key] = sum(b.diagnostics[key] for b in batches)
    counts = Counter()
    for batch in batches:
        counts.update(batch.diagnostics["sample_count_histogram"])
    diagnostics["sample_count_histogram"] = dict(counts)
    if "multitemporal" in diagnostics:
        # Recalculate means on the original ordered windows, avoiding even a
        # small numerical difference from averaging per-animal means.
        diagnostics["multitemporal"] = context_diagnostics(meta, config)
    if "motion" in diagnostics:
        available = diagnostics["motion"]["availability"]
        for width in available:
            available[width] = sum(b.diagnostics["motion"]["availability"][width] for b in batches)
    return FeatureBatch(X, y, meta, diagnostics)


def target_mask(labels, config):
    """Apply annotation normalization once per distinct source label."""
    values = pd.Series(labels, copy=False)
    distinct = pd.Series(values.unique())
    normalized = distinct.astype(str).str.strip().str.casefold()
    if config.get("unlabelled_policy") == "context_only":
        exclude = normalized.isin(["other", "not labelled", "unlabelled"]) | normalized.str.fullmatch(r"0(?:\.0+)?")
    elif config["other_policy"] == "exclude":
        exclude = normalized.eq("other")
    else:
        return pd.Series(True, index=values.index)
    return ~values.isin(distinct[exclude])


def effective_sensor_flags(config: dict) -> dict:
    """Resolve additive sensor controls, including configurations saved earlier.

    Acceleration mode has always excluded magnetometry. The explicit switch can
    also remove it from combined/invariant features without altering VeDBA.
    """
    f = config["features"]
    return {"include_magnetometer": bool(f.get("include_magnetometer", True)) and f["feature_set"] != "acceleration",
            "include_vedba": bool(f.get("include_vedba", True))}


def feature_spec(config: dict) -> list[dict]:
    errors = context_config_errors(config)
    if errors:
        raise ValueError("; ".join(errors))
    spec = _local_feature_spec(config) + context_feature_spec(config) + motion_feature_spec(config)
    if config["features"].get("vedba_source") == "ddmt":
        for item in spec:
            if item["family"] != "VeDBA":
                continue
            item.update(formula=item["formula"].replace("baseline-derived VeDBA", "supplied DDMT VeDBA"),
                        derivation="Supplied DDMT VeDBA on the prepared clock. Source processing is external.",
                        smoothing_samples=1, smoothing_polyorder=0, static_samples=0, static_window_seconds=0,
                        smoothing_time_basis="No additional Studio SG smoothing applied to the supplied scalar.")
    return spec


def context_description(config, *, describe_weighting=True):
    """Report the selected feature schema without assuming all sensors/scales."""
    f = config["features"]
    if f.get("multitemporal", "off") != "context_v1":
        return ""
    local, context, motion = _local_feature_spec(config), context_feature_spec(config), motion_feature_spec(config)
    additions = (f" and {len(motion)} motion features" if motion else "")
    weighting = "duration-weighted " if describe_weighting else ""
    text = (f"The exploratory context_v1 representation retained {len(local)} local features and added "
            f"{len(context)} {weighting}sensor-context features over centered {context_width_text(f)} neighborhoods"
            f"{additions} ({len(local)+len(context)+len(motion)} candidate columns).")
    if f.get("relative_posture"):
        text += " Relative posture features describe static direction changes and dynamic energy along the static vector at 3 and 10 seconds."
    if f.get("raw_gait"):
        text += " Gait features combine 1- and 3-second raw acceleration peaks and filtering residuals with 3-second raw-axis spectra."
    return text


def _local_feature_spec(config: dict) -> list[dict]:
    f = config["features"]
    flags = effective_sensor_flags(config)
    hz = float(f["target_hz"])
    n = round(float(f["window_seconds"]) * hz)
    variable = config.get("timestamp_policy") in {"uniform_within_second", "exact_elapsed"}
    stats = ["mean", "median", "std", "min", "max", "skewness", "kurtosis"] if variable else (["mean"] if n == 1 else (["mean", "std", "min", "max"] if n < 4 else
              ["mean", "median", "std", "min", "max", "skewness", "kurtosis"]))
    if f["feature_set"] == "invariant":
        channels = ["acc_magnitude", "acc_change"]
        if flags["include_magnetometer"]:
            channels += ["mag_magnitude", "mag_change"]
    else:
        channels = ["acc_x", "acc_y", "acc_z"]
        if flags["include_magnetometer"]:
            channels += ["mag_x", "mag_y", "mag_z"]
    if flags["include_vedba"]:
        channels.append("vedba")
    if f.get("include_pose"):
        channels += ["pitch", "roll"]
    formulas = {
        "mean": "arithmetic mean", "median": "median", "std": "sample standard deviation (ddof=1)",
        "min": "minimum", "max": "maximum", "skewness": "bias-corrected skewness; undefined for constant windows",
        "kurtosis": "bias-corrected Fisher excess kurtosis; undefined for constant windows",
    }
    result = []
    for channel in channels:
        family = ("magnetometry" if channel.startswith("mag_") else
                  "VeDBA" if channel == "vedba" else "posture" if channel in {"pitch", "roll"} else "acceleration")
        unit = ("degrees" if family == "posture" else config.get("metadata", {}).get(
            "magnetometer_units" if family == "magnetometry" else "acceleration_units", "input sensor units"))
        for stat in stats:
            result.append({"feature": channel + "__" + stat, "source": channel, "family": family,
                "units": "dimensionless" if stat in {"skewness", "kurtosis"} else unit,
                "formula": formulas[stat], "window_seconds": f["window_seconds"],
                "samples_per_window": "variable; actual retained count recorded per window" if variable else n,
                "nominal_samples_per_window": n, "minimum_samples_for_statistic": 1 if stat == "mean" else 4 if stat in {"median", "skewness", "kurtosis"} else 2,
                "stride_seconds": f["stride_seconds"],
                "acquisition_hz": config["sampling_hz"], "processed_hz": hz,
                "frequency_basis": ("Recorded elapsed-time timestamps; all retained rows inside the physical window contribute. Nominal Hz does not replace the recorded clock." if config.get("timestamp_policy") == "exact_elapsed" else
                    "Nominal settings only; actual source-second counts vary. target_hz sets a row-thinning ratio, not verified retained Hz." if variable else "configured native and retained sample rates"),
                "smoothing_samples": f["smoothing_samples"], "smoothing_polyorder": f["smoothing_polyorder"],
                "smoothing_time_basis": ("sample-index SG with physical duration determined by recorded timestamps" if config.get("timestamp_policy") == "exact_elapsed" else
                    "sample-index SG with variable physical duration on the reconstructed clock" if variable else "fixed retained-sample SG"),
                "static_samples": ("variable" if variable else max(1, round(float(f["static_window_seconds"]) * hz))) if family in {"VeDBA", "posture"} else 0,
                "static_window_seconds": f["static_window_seconds"] if family in {"VeDBA", "posture"} else 0,
                **flags,
                "missing_rule": ("Actual singleton windows contain means only; 2–3 samples use mean/std/min/max, and median/skewness/kurtosis require at least 4. Unavailable statistics are NaN, never fabricated. " if variable else "") + "Undefined higher moments become NaN; retain columns finite in training, then training-only median imputation.",
                "derivation": ("sqrt(sum((a - centered local mean(a))^2)); recomputed after decimation and SG filtering"
                    if channel == "vedba" else "pitch=atan2(-ax,sqrt(ay^2+az^2)); roll=atan2(ay,az), in degrees, using centered local mean acceleration; sensor-frame convention, not automatically anatomical"
                    if family == "posture" else "Euclidean vector norm; change is adjacent retained-vector difference norm"
                    if f["feature_set"] == "invariant" else "partition-local filtered sensor axis")})
    return result


def _window_bout_ids(run, starts, ends, labels):
    """Serialize each single-bout ID once; resolve label-specific overlaps exactly."""
    bouts = run["_bout"].to_numpy(dtype=str)
    runs = np.r_[0, np.cumsum(bouts[1:] != bouts[:-1])]
    single = runs[starts] == runs[ends - 1]
    result = np.empty(len(starts), dtype=object)
    if single.any():
        codes, names = pd.factorize(bouts[starts[single]], sort=False)
        encoded = np.asarray([json.dumps([name], separators=(",", ":")) for name in names],
                             dtype=object)
        result[single] = encoded[codes]
    if not single.all():
        raw_labels = run["_label"].to_numpy(dtype=str)
        for i in np.flatnonzero(~single):
            a, b = starts[i], ends[i]
            matching = bouts[a:b][raw_labels[a:b] == labels[i]]
            result[i] = json.dumps(np.unique(matching).tolist(), separators=(",", ":"))
    return result


def extract_features(rows: pd.DataFrame, config: dict, check_cancel: Callable | None = None, *, training=False) -> FeatureBatch:
    """Build fixed-size features without crossing any raw partition boundary.

    Labels use *all original annotations* in the physical window, including raw
    rows skipped by decimation. They are used only for targets and coverage.
    The point-decimation phase is fixed by the original recording ordinal.
    """
    errors = context_config_errors(config)
    if errors:
        raise ValueError("; ".join(errors))
    if config.get("timestamp_policy") in {"uniform_within_second", "exact_elapsed"}:
        # scipy reports catastrophic cancellation for the documented missing
        # higher moments of nearly constant windows. Install this filter once
        # in the caller, never in concurrently running window jobs.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Precision loss occurred.*", category=RuntimeWarning)
            batch = _elapsed_batch(rows, config, check_cancel, training)
        if config.get("label_pooling", "off") == "locomotion" and len(batch.y):
            batch.meta["original_label"] = batch.y.copy()
            batch.y = np.where(np.isin(batch.y, ["Running", "Trotting"]), "Fast locomotion", batch.y)
            batch.meta["label"] = batch.y
        return batch
    f = config["features"]
    flags = effective_sensor_flags(config)
    static_used = flags["include_vedba"] or bool(f.get("include_pose"))
    source_hz, hz = float(config["sampling_hz"]), float(f["target_hz"])
    factor = round(source_hz / hz)
    n, stride = round(f["window_seconds"] * hz), round(f["stride_seconds"] * hz)
    nraw = round(f["window_seconds"] * source_hz)
    spec = _local_feature_spec(config)
    channels = list(dict.fromkeys(s["source"] for s in spec))
    stats = list(dict.fromkeys(s["feature"].split("__", 1)[1] for s in spec))
    Xs, metas, ys = [], [], []
    diagnostic = {"raw_rows": len(rows), "windows": 0, "transition_windows_dropped": 0,
                  "tie_windows_dropped": 0, "short_runs": 0, "runs": 0,
                  "decimation": "point subsampling of original raw rows before new filtering; no anti-alias filter",
                  "supplied_vedba_used": False, "effective_sensor_flags": flags,
                  "static_acceleration_computed": static_used,
                  "vedba_computed": flags["include_vedba"],
                  "processing_scope": "Only the supplied partition's continuous animal/recording runs are processed. Missing ordinals split runs before smoothing, static estimation and feature construction."}
    ordered = rows.sort_values(["_segment", "_ordinal"], kind="stable")
    for _, group in ordered.groupby("_segment", sort=False):
        # Removed Other observations, embargoes and held-out blocks leave holes.
        cuts = np.r_[0, np.flatnonzero(np.diff(group["_ordinal"].to_numpy()) != 1) + 1, len(group)]
        for left, right in zip(cuts[:-1], cuts[1:]):
            if check_cancel:
                check_cancel()
            run = group.iloc[left:right].reset_index(drop=True)
            diagnostic["runs"] += 1
            retained = np.flatnonzero(run["_ordinal"].to_numpy() % factor == 0)
            if len(retained) < n or len(run) < nraw:
                diagnostic["short_runs"] += 1
                continue
            vals = run.iloc[retained]
            base_names = ["acc_x", "acc_y", "acc_z"]
            if flags["include_magnetometer"]:
                base_names += ["mag_x", "mag_y", "mag_z"]
            base = vals[base_names].to_numpy(dtype=float)
            sg = int(f["smoothing_samples"])
            if sg > 1:
                if len(base) < sg:
                    diagnostic["short_runs"] += 1
                    continue
                base = savgol_filter(base, sg, int(f["smoothing_polyorder"]), axis=0, mode="interp")
            signal = dict(zip(base_names, base.T))
            acc = base[:, :3]
            static_n = max(1, round(float(f["static_window_seconds"]) * hz)) if static_used else 0
            if static_used:
                static = uniform_filter1d(acc, size=static_n, axis=0, mode="nearest")
            if flags["include_vedba"]:
                signal["vedba"] = np.linalg.norm(acc - static, axis=1)
            if f["feature_set"] == "invariant":
                signal.update({"acc_magnitude": np.linalg.norm(acc, axis=1),
                    "acc_change": np.r_[0.0, np.linalg.norm(np.diff(acc, axis=0), axis=1)]})
                if flags["include_magnetometer"]:
                    mag = base[:, 3:6]
                    signal.update({"mag_magnitude": np.linalg.norm(mag, axis=1),
                        "mag_change": np.r_[0.0, np.linalg.norm(np.diff(mag, axis=0), axis=1)]})
            if f.get("include_pose"):
                signal["pitch"] = np.degrees(np.arctan2(-static[:, 0], np.hypot(static[:, 1], static[:, 2])))
                signal["roll"] = np.degrees(np.arctan2(static[:, 1], static[:, 2]))
                no_gravity = np.linalg.norm(static, axis=1) < np.finfo(float).eps
                signal["pitch"][no_gravity] = np.nan
                signal["roll"][no_gravity] = np.nan
            matrix = np.column_stack([signal[c] for c in channels])
            starts = np.arange(0, len(base) - n + 1, stride)
            starts = starts[retained[starts] + nraw <= len(run)]
            if not len(starts):
                continue
            raw_starts = retained[starts]
            label_views = np.lib.stride_tricks.sliding_window_view(run["_label"].to_numpy(), nraw)[raw_starts]
            uniform = np.all(label_views == label_views[:, :1], axis=1)
            labels = label_views[:, 0].copy()
            valid = np.ones(len(starts), dtype=bool)
            if f["transition_policy"] == "drop":
                valid = uniform
                diagnostic["transition_windows_dropped"] += int((~valid).sum())
            else:
                for i in np.flatnonzero(~uniform):
                    unique, counts = np.unique(label_views[i], return_counts=True)
                    winners = unique[counts == counts.max()]
                    if len(winners) != 1:
                        valid[i] = False
                        diagnostic["tie_windows_dropped"] += 1
                    else:
                        labels[i] = winners[0]
            starts, raw_starts, labels = starts[valid], raw_starts[valid], labels[valid]
            if not len(starts):
                continue
            windows = np.lib.stride_tricks.sliding_window_view(matrix, n, axis=0)[starts]
            values = {"mean": windows.mean(axis=-1)}
            if n >= 2:
                values.update(std=windows.std(axis=-1, ddof=1), min=windows.min(axis=-1), max=windows.max(axis=-1))
            if n >= 4:
                values["median"] = np.median(windows, axis=-1)
                # Standardised moments are undefined for constant channels.
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    values["skewness"] = skew(windows, axis=-1, bias=False)
                    values["kurtosis"] = kurtosis(windows, axis=-1, fisher=True, bias=False)
            features = {c + "__" + st: values[st][:, j] for j, c in enumerate(channels) for st in stats}
            start_rows = run.iloc[raw_starts]
            end_rows = run.iloc[raw_starts + nraw - 1]
            # Full filter support is confined to this run. The manifest exposes
            # its first/last row in addition to the labelled feature window.
            # SG mode='interp' fits all sg samples at the edges, so its edge
            # support can exceed the usual half-window radius. Over-report
            # support conservatively rather than omitting influencing samples.
            # A disabled derivation contributes no filter support. Adjacent
            # vector-change features need one prior retained sample. The static
            # filter is centered with the documented even-window asymmetry.
            static_left = static_n // 2 if static_used else 0
            static_right = (static_n - 1) // 2 if static_used else 0
            previous_sample = int(f["feature_set"] == "invariant")
            left_radius = max(static_left, previous_sample) + sg - 1
            right_radius = static_right + sg - 1
            support_first = retained[np.maximum(0, starts - left_radius)]
            support_last = retained[np.minimum(len(retained) - 1, starts + n - 1 + right_radius)]
            bout_ids = _window_bout_ids(run, raw_starts, raw_starts + nraw, labels)
            meta = pd.DataFrame({"animal_id": start_rows["_animal"].to_numpy(),
                "session_id": start_rows["_session"].to_numpy(), "segment_id": start_rows["_segment"].to_numpy(),
                "timestamp": start_rows["_timestamp"].astype(str).to_numpy(),
                "raw_start_row": start_rows["_row_id"].to_numpy(), "raw_end_row": end_rows["_row_id"].to_numpy(),
                "support_start_row": run.iloc[support_first]["_row_id"].to_numpy(),
                "support_end_row": run.iloc[support_last]["_row_id"].to_numpy(),
                "processing_run_start_row": int(run["_row_id"].iloc[0]),
                "processing_run_end_row": int(run["_row_id"].iloc[-1]),
                "bout_ids": bout_ids, "label": labels,
                "window_seconds": f["window_seconds"], "samples_per_window": n})
            Xs.append(pd.DataFrame(features)); ys.append(labels); metas.append(meta)
    names = [s["feature"] for s in spec]
    X = pd.concat(Xs, ignore_index=True)[names] if Xs else pd.DataFrame(columns=names, dtype=float)
    meta = pd.concat(metas, ignore_index=True) if metas else pd.DataFrame()
    y = np.concatenate(ys).astype(str) if ys else np.array([], dtype=str)
    X = X.replace([np.inf, -np.inf], np.nan)
    diagnostic["windows"] = len(X)
    diagnostic["nan_features"] = int(X.isna().sum().sum())
    return FeatureBatch(X, y, meta, diagnostic)


def ordered_rows(rows):
    """Use canonical order directly or stably sort arbitrary raw partitions."""
    segments = rows["_segment"].to_numpy()
    ordinals = rows["_ordinal"].to_numpy()
    if (np.any(segments[1:] < segments[:-1]) or
            np.any((segments[1:] == segments[:-1]) & (ordinals[1:] < ordinals[:-1]))):
        return rows.sort_values(["_segment", "_ordinal"], kind="stable")
    return rows


def _run_bounds(ordered):
    segments = ordered["_segment"].to_numpy()
    ordinals = ordered["_ordinal"].to_numpy()
    breaks = (segments[1:] != segments[:-1]) | (np.diff(ordinals) != 1)
    return np.r_[0, np.flatnonzero(breaks) + 1, len(ordered)]


# A task needs enough native samples to amortize DataFrame and thread overhead.
_MIN_ROWS_PER_WORKER = 16_384
_MIN_PARALLEL_RUN_ROWS = 65_536


def _elapsed_batch(rows, config, check_cancel, training):
    ordered = ordered_rows(rows)
    threads = int(config.get("tuning", {}).get("threads", 1))
    budget = max(1, min(threads, len(ordered) // _MIN_ROWS_PER_WORKER))
    bounds = _run_bounds(ordered)
    longest_run = int(np.diff(bounds).max())
    # Short recordings mainly dispatch small pandas/NumPy operations. Thread
    # pools for these cost more than the useful parallel work they expose.
    if longest_run < _MIN_PARALLEL_RUN_ROWS:
        budget = 1
    if budget > 1:
        budget, concurrent_runs = feature_budgets(budget, longest_run)
    else:
        concurrent_runs = 1
    if concurrent_runs == 1 or len(bounds) == 2:
        return _extract_reconstructed_features(ordered, config, check_cancel, training=training,
                                               bounds=bounds, workers=budget)

    # Use only real run boundaries. Divide the remaining CPU budget between
    # simultaneous partitions so long recordings can also parallelize their
    # context and motion windows without restarting any filters at chunk edges.
    targets = np.linspace(0, len(ordered), concurrent_runs + 1)
    split_indices = np.unique(np.searchsorted(bounds, targets))
    partitions = list(zip(split_indices[:-1], split_indices[1:]))
    lengths = np.diff(bounds[split_indices])
    slots = np.ones(len(partitions), dtype=int)
    for _ in range(budget - len(partitions)):
        slots[np.argmax(lengths / slots)] += 1

    def build(item):
        (first, last), workers = item
        start, stop = bounds[first], bounds[last]
        return _extract_reconstructed_features(ordered.iloc[start:stop], config, check_cancel,
            training=training, bounds=bounds[first:last + 1] - start, workers=int(workers))

    batches = list(bounded_map(build, zip(partitions, slots), len(partitions)))
    return batches[0] if len(batches) == 1 else combine_batches(batches, config)


def _reconstructed_geometry(rows, config, check_cancel=None, *, training=False, bounds=None):
    """Shared, statistics-free eligibility for elapsed-time windows.

    All grids originate at the original segment's declared start. Removed
    rows create processing holes; neither a held-out boundary nor a retained
    decimation sample changes the grid phase. Every source row remains in the
    canonical dataset; this iterator only identifies eligible feature windows.
    """
    f = config["features"]
    factor = round(float(config["sampling_hz"]) / float(f["target_hz"]))
    width_ns = max(1, round(float(f["window_seconds"]) * 1e9))
    stride_ns = max(1, round(float(f["stride_seconds"]) * 1e9))
    augment = training and config.get("training", {}).get("rare_phase_augmentation", False)
    grid_stride_ns = 250_000_000 if augment else stride_ns
    if bounds is None:
        rows = ordered_rows(rows)
        bounds = _run_bounds(rows)
    for left, right in zip(bounds[:-1], bounds[1:]):
        if left == right:
            continue
        if check_cancel:
            check_cancel()
        run = rows.iloc[left:right]
        retained = np.flatnonzero(run["_ordinal"].to_numpy() % factor == 0)
        detail = {"runs": 1, "short_runs": 0, "transition_windows_dropped": 0,
                  "tie_windows_dropped": 0, "empty_time_windows_dropped": 0}
        result = {"run": run, "retained": retained, "diagnostics": detail, "labels": np.array([], dtype=str)}
        if len(retained) < int(f["smoothing_samples"]):
            detail["short_runs"] = 1
            yield result
            continue
        times = run["_time_ns"].to_numpy(dtype=np.int64)
        anchor = int(run["_segment_start_ns"].iloc[0])
        first = max(0, (int(times[0]) - anchor + grid_stride_ns - 1) // grid_stride_ns)
        final_start = int(run["_sample_end_ns"].iloc[-1]) - width_ns
        if anchor + first * grid_stride_ns > final_start:
            detail["short_runs"] = 1
            yield result
            continue
        window_starts = np.arange(anchor + first * grid_stride_ns, final_start + 1, grid_stride_ns, dtype=np.int64)
        window_ends = window_starts + width_ns
        raw_starts = np.searchsorted(times, window_starts, side="left")
        raw_ends = np.searchsorted(times, window_ends, side="left")
        starts = np.searchsorted(retained, raw_starts, side="left")
        ends = np.searchsorted(retained, raw_ends, side="left")
        valid = (raw_ends > raw_starts) & (ends > starts)
        detail["empty_time_windows_dropped"] = int((~valid).sum())
        raw_starts, raw_ends, starts, ends, window_starts, window_ends = [
            value[valid] for value in [raw_starts, raw_ends, starts, ends, window_starts, window_ends]]
        if not len(raw_starts):
            yield result
            continue
        all_labels = run["_label"].to_numpy(dtype=str)
        transitions = np.r_[0, np.cumsum(all_labels[1:] != all_labels[:-1])]
        pure = transitions[raw_ends-1] == transitions[raw_starts]
        labels = all_labels[raw_starts].copy()
        valid = np.ones(len(labels), dtype=bool)
        if f["transition_policy"] == "drop":
            valid = pure
            detail["transition_windows_dropped"] = int((~pure).sum())
        else:
            for i in np.flatnonzero(~pure):
                unique, counts = np.unique(all_labels[raw_starts[i]:raw_ends[i]], return_counts=True)
                winners = unique[counts == counts.max()]
                if len(winners) != 1:
                    valid[i] = False
                    detail["tie_windows_dropped"] += 1
                else:
                    labels[i] = winners[0]
        if config.get("unlabelled_policy") == "context_only":
            target_allowed = target_mask(run["_label"], config).to_numpy()
            invalid_prefix = np.r_[0, np.cumsum(~target_allowed)]
            target_valid = invalid_prefix[raw_ends] == invalid_prefix[raw_starts]
            detail["unlabelled_windows_dropped"] = int((valid & ~target_valid).sum())
            valid &= target_valid
        if augment:
            baseline = (window_starts-anchor) % stride_ns == 0
            epochs = (window_starts-anchor) // stride_ns
            eligible_epochs = set(zip(epochs[valid & baseline].tolist(), labels[valid & baseline].tolist()))
            # Additional phases augment supported rare epochs only. They
            # never create an extra test center or a partially labelled target.
            additional = np.array([(int(epoch), str(label)) in eligible_epochs
                and label in {"Running", "Trotting"} for epoch, label in zip(epochs, labels)])
            valid &= baseline | additional
        result.update(dict(zip(["raw_starts", "raw_ends", "starts", "ends", "window_starts", "window_ends", "labels"],
            [value[valid] for value in [raw_starts, raw_ends, starts, ends, window_starts, window_ends, labels]])))
        yield result


def count_reconstructed_windows(rows, config):
    """Exact elapsed-time and label eligibility count without sensor features."""
    return sum(len(item["labels"]) for item in _reconstructed_geometry(rows, config))


def _extract_reconstructed_features(rows, config, check_cancel=None, *, training=False, bounds=None, workers=1):
    f = config["features"]
    flags = effective_sensor_flags(config)
    ddmt = f.get("vedba_source") == "ddmt"
    static_used = flags["include_vedba"] or bool(f.get("include_pose"))
    local_spec = _local_feature_spec(config)
    spec = local_spec + context_feature_spec(config) + motion_feature_spec(config)
    multitemporal = f.get("multitemporal", "off") == "context_v1"
    channels = list(dict.fromkeys(item["source"] for item in local_spec))
    names = [item["feature"] for item in spec]
    diagnostic = {"raw_rows": len(rows), "windows": 0, "transition_windows_dropped": 0,
        "tie_windows_dropped": 0, "short_runs": 0, "runs": 0, "empty_time_windows_dropped": 0, "unlabelled_windows_dropped": 0,
        "supplied_vedba_used": ddmt, "effective_sensor_flags": flags,
        "static_acceleration_computed": static_used, "vedba_computed": flags["include_vedba"] and not ddmt,
        "timestamp_policy": config.get("timestamp_policy"), "sample_count_histogram": {},
        "decimation": "optional original-ordinal row thinning by nominal sampling_hz/target_hz; no resampling, interpolation or verified physical target rate",
        "processing_scope": "New processing remains within each assigned continuous run. Windows and static means use assumed reconstructed elapsed time; sample-index SG has variable physical support. Source repeats are retained and flagged, never removed solely for repetition."}
    Xs, ys, metas = [], [], []
    for geometry in _reconstructed_geometry(rows, config, check_cancel, training=training, bounds=bounds):
        for key, value in geometry["diagnostics"].items():
            diagnostic[key] += value
        if not len(geometry["labels"]):
            continue
        run, retained = geometry["run"], geometry["retained"]
        vals = run if len(retained) == len(run) else run.iloc[retained]
        base_names = ["acc_x", "acc_y", "acc_z"] + (["mag_x", "mag_y", "mag_z"] if flags["include_magnetometer"] else [])
        base = vals[base_names].to_numpy(dtype=float)
        raw_motion = f.get("motion") == "motion_v1" and f.get("motion_source", "filtered") == "raw"
        raw_acc = base[:, :3].copy() if raw_motion or f.get("raw_gait") else None
        sg = int(f["smoothing_samples"])
        if sg > 1:
            base = savgol_filter(base, sg, int(f["smoothing_polyorder"]), axis=0, mode="interp")
        signal = dict(zip(base_names, base.T))
        acc = base[:, :3]
        retained_times = vals["_time_ns"].to_numpy(dtype=np.int64)
        static_left = static_right = None
        if static_used:
            half = round(float(f["static_window_seconds"]) * 1e9 / 2)
            static_left = np.searchsorted(retained_times, retained_times-half, side="left")
            static_right = np.searchsorted(retained_times, retained_times+half, side="right")
            prefix = np.vstack([np.zeros((1,3)), np.cumsum(acc, axis=0)])
            static = (prefix[static_right]-prefix[static_left]) / (static_right-static_left)[:, None]
        if flags["include_vedba"]:
            # Local statistics and all duration-weighted contexts share this
            # scalar. Motion and posture still require the measured XYZ vectors.
            signal["vedba"] = (vals["vedba_ddmt"].to_numpy(dtype=float) if ddmt else
                               np.linalg.norm(acc-static, axis=1))
        if f["feature_set"] == "invariant":
            signal.update(acc_magnitude=np.linalg.norm(acc, axis=1),
                          acc_change=np.r_[0.0, np.linalg.norm(np.diff(acc, axis=0), axis=1)])
            if flags["include_magnetometer"]:
                mag = base[:, 3:6]
                signal.update(mag_magnitude=np.linalg.norm(mag, axis=1),
                              mag_change=np.r_[0.0, np.linalg.norm(np.diff(mag, axis=0), axis=1)])
        if f.get("include_pose"):
            signal["pitch"] = np.degrees(np.arctan2(-static[:,0], np.hypot(static[:,1], static[:,2])))
            signal["roll"] = np.degrees(np.arctan2(static[:,1], static[:,2]))
            no_gravity = np.linalg.norm(static, axis=1) < np.finfo(float).eps
            signal["pitch"][no_gravity] = np.nan
            signal["roll"][no_gravity] = np.nan
        matrix = np.column_stack([signal[channel] for channel in channels])
        starts, ends = geometry["starts"], geometry["ends"]
        sizes = ends-starts
        features = {item["feature"]: np.full(len(starts), np.nan) for item in local_spec}

        def local_statistics(item):
            size, index = item
            windows = np.lib.stride_tricks.sliding_window_view(matrix, int(size), axis=0)[starts[index]]
            values = {"mean": windows.mean(axis=-1)}
            if size >= 2:
                values.update(std=windows.std(axis=-1, ddof=1), min=windows.min(axis=-1), max=windows.max(axis=-1))
            if size >= 4:
                values["median"] = np.median(windows, axis=-1)
                values["skewness"] = skew(windows, axis=-1, bias=False)
                values["kurtosis"] = kurtosis(windows, axis=-1, bias=False, fisher=True)
            for statistic, value in values.items():
                for j, channel in enumerate(channels):
                    features[channel+"__"+statistic][index] = value[:,j]

        def local_blocks():
            histogram = diagnostic["sample_count_histogram"]
            for size in np.unique(sizes):
                indices = np.flatnonzero(sizes == size)
                histogram[str(size)] = histogram.get(str(size), 0) + len(indices)
                # Limit gathered windows and scipy's temporary moment arrays.
                max_windows = max(1, 250_000 // (int(size) * len(channels)))
                block_size = min(max_windows, max(512, (len(indices) + workers - 1) // workers))
                for offset in range(0, len(indices), block_size):
                    yield size, indices[offset:offset + block_size]

        local_workers = min(workers, max(1, len(starts) // 512))
        for _ in bounded_map(local_statistics, local_blocks(), local_workers):
            if check_cancel:
                check_cancel()
        left = np.maximum(0, starts-int(f["feature_set"] == "invariant"))
        right = ends-1
        context_meta = {}
        if multitemporal:
            if check_cancel:
                check_cancel()
            # The source is the entire continuous run, including samples from
            # mixed-label windows that are ineligible as center targets. Neither
            # annotations nor bout IDs enter this sensor-only helper.
            extra, context_meta, context_left, context_right = build_context_features(
                retained_times, vals["_sample_end_ns"].to_numpy(dtype=np.int64),
                acc, base[:,3:6] if flags["include_magnetometer"] else None,
                signal["vedba"], geometry["window_starts"], geometry["window_ends"],
                widths=context_widths(f), workers=workers, check_cancel=check_cancel)
            features.update(extra)
            left, right = np.minimum(left, context_left), np.maximum(right, context_right)
        if f.get("motion", "off") == "motion_v1":
            motion_acc, motion_static = acc, static
            if raw_motion:
                # Keep the established 104 filtered predictors exactly as they
                # are; only the additional motion branch bypasses new SG.
                raw_prefix = np.vstack([np.zeros((1,3)), np.cumsum(raw_acc, axis=0)])
                motion_acc = raw_acc
                motion_static = (raw_prefix[static_right]-raw_prefix[static_left]) / (static_right-static_left)[:, None]
            extra, motion_meta, motion_left, motion_right = build_motion_features(
                retained_times, vals["_sample_end_ns"].to_numpy(dtype=np.int64),
                motion_acc, motion_static, geometry["window_starts"], geometry["window_ends"], check_cancel,
                relative_posture=f.get("relative_posture", False), workers=workers,
                grid_origin_ns=rows.attrs.get("motion_grid_origin_ns"),
                raw_gait_acc=raw_acc if f.get("raw_gait") else None)
            features.update(extra)
            context_meta.update(motion_meta)
            left, right = np.minimum(left, motion_left), np.maximum(right, motion_right)
        if static_used:
            # Every context VeDBA sample includes its own static estimate.
            # Static bounds are monotone along a run, so endpoint expansion
            # contains the support of all interior samples as well.
            left = np.minimum(left, static_left[left if multitemporal else starts])
            right = np.maximum(right, static_right[right if multitemporal else ends-1]-1)
        left = retained[np.maximum(0, left-(sg-1))]
        right = retained[np.minimum(len(retained)-1, right+(sg-1))]
        raw_starts, raw_ends, labels = geometry["raw_starts"], geometry["raw_ends"], geometry["labels"]
        row_ids = run["_row_id"].to_numpy()
        bout_ids = _window_bout_ids(run, raw_starts, raw_ends, labels)
        meta = pd.DataFrame({"animal_id": run["_animal"].to_numpy()[raw_starts], "session_id": run["_session"].to_numpy()[raw_starts],
            "segment_id": run["_segment"].to_numpy()[raw_starts], "timestamp": pd.to_datetime(geometry["window_starts"], utc=True).astype(str),
            "raw_start_row": row_ids[raw_starts], "raw_end_row": row_ids[raw_ends - 1],
            "support_start_row": row_ids[left], "support_end_row": row_ids[right],
            "processing_run_start_row": int(run["_row_id"].iloc[0]), "processing_run_end_row": int(run["_row_id"].iloc[-1]),
            "bout_ids": bout_ids, "label": labels, "window_seconds": f["window_seconds"],
            "samples_per_window": sizes, "raw_samples_per_window": raw_ends-raw_starts,
            "window_start_ns": geometry["window_starts"], "window_end_ns": geometry["window_ends"],
            "timestamp_policy": config.get("timestamp_policy")})
        anchor = int(run["_segment_start_ns"].iloc[0])
        meta["augmented_phase"] = (geometry["window_starts"]-anchor) % round(float(f["stride_seconds"])*1e9) != 0
        if multitemporal:
            for key, value in context_meta.items():
                meta[key] = value
            meta["multitemporal"] = "context_v1"
        if f.get("motion") == "motion_v1":
            meta["motion_source"] = f.get("motion_source", "filtered")
        Xs.append(pd.DataFrame(features)); ys.append(labels); metas.append(meta)
    X = pd.concat(Xs, ignore_index=True)[names] if Xs else pd.DataFrame(columns=names, dtype=float)
    X = X.replace([np.inf, -np.inf], np.nan)
    meta = pd.concat(metas, ignore_index=True) if metas else pd.DataFrame()
    y = np.concatenate(ys).astype(str) if ys else np.array([], dtype=str)
    diagnostic.update(windows=len(X), nan_features=int(X.isna().sum().sum()))
    if config.get("timestamp_policy") == "exact_elapsed":
        diagnostic["processing_scope"] = "New processing remains within each assigned continuous run. Windows and static means use recorded elapsed time; sample-index SG retains its documented variable physical support. Unlabelled rows can contribute signal context but never a supervised target."
    diagnostic["augmented_training_windows"] = int(meta.get("augmented_phase", pd.Series(dtype=bool)).sum())
    if multitemporal:
        diagnostic["multitemporal"] = context_diagnostics(meta, config)
    if f.get("motion", "off") == "motion_v1":
        diagnostic["motion"] = {"mode": "motion_v1", "additional_feature_count": len(motion_feature_spec(config)),
            "relative_posture": bool(f.get("relative_posture")), "raw_gait": bool(f.get("raw_gait")),
            "total_feature_count": len(spec), "scales_seconds": [1,3,10],
            "input_signal": f.get("motion_source", "filtered"),
            "smoothing_samples": 1 if f.get("motion_source") == "raw" else int(f["smoothing_samples"]),
            "spectral_scales_seconds": [3,10], "minimum_coverage_fraction": .8,
            "availability": {str(width): int(meta.get(f"motion_{width}s_available", pd.Series(dtype=bool)).sum()) for width in (1,3,10)},
            "interpretation": "Sensor-frame motion and stability; spectral peaks describe the exported dynamic magnitude, not a calibrated anatomical gait frequency."}
    return FeatureBatch(X, y, meta, diagnostic)

