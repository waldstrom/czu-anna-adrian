"""Partition-local signal processing. Metadata and annotations never enter X.

This module accepts an already partitioned canonical raw-row table. It splits it
again at every missing ordinal, animal/session boundary and recording gap. Thus
even an inner-validation partition cannot borrow signal from its complement.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Callable

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.signal import savgol_filter
from scipy.stats import skew, kurtosis


@dataclass
class FeatureBatch:
    X: pd.DataFrame
    y: np.ndarray
    meta: pd.DataFrame
    diagnostics: dict


def effective_sensor_flags(config: dict) -> dict:
    """Resolve additive sensor controls, including configurations saved earlier.

    Acceleration mode has always excluded magnetometry. The explicit switch can
    also remove it from combined/invariant features without altering VeDBA.
    """
    f = config["features"]
    return {"include_magnetometer": bool(f.get("include_magnetometer", True)) and f["feature_set"] != "acceleration",
            "include_vedba": bool(f.get("include_vedba", True))}


def feature_spec(config: dict) -> list[dict]:
    f = config["features"]
    flags = effective_sensor_flags(config)
    hz = float(f["target_hz"])
    n = round(float(f["window_seconds"]) * hz)
    stats = ["mean"] if n == 1 else (["mean", "std", "min", "max"] if n < 4 else
              ["mean", "median", "std", "min", "max", "skewness", "kurtosis"])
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
                "samples_per_window": n, "stride_seconds": f["stride_seconds"],
                "acquisition_hz": config["sampling_hz"], "processed_hz": hz,
                "smoothing_samples": f["smoothing_samples"], "smoothing_polyorder": f["smoothing_polyorder"],
                "static_samples": max(1, round(float(f["static_window_seconds"]) * hz)) if family in {"VeDBA", "posture"} else 0,
                **flags,
                "missing_rule": "Undefined higher moments become NaN; retain columns finite in training, then training-only median imputation.",
                "derivation": ("sqrt(sum((a - centered local mean(a))^2)); recomputed after decimation and SG filtering"
                    if channel == "vedba" else "pitch=atan2(-ax,sqrt(ay^2+az^2)); roll=atan2(ay,az), in degrees, using centered local mean acceleration; sensor-frame convention, not automatically anatomical"
                    if family == "posture" else "Euclidean vector norm; change is adjacent retained-vector difference norm"
                    if f["feature_set"] == "invariant" else "partition-local filtered sensor axis")})
    return result


def extract_features(rows: pd.DataFrame, config: dict, check_cancel: Callable | None = None) -> FeatureBatch:
    """Build fixed-size features without crossing any raw partition boundary.

    Labels use *all original annotations* in the physical window, including raw
    rows skipped by decimation. They are used only for targets and coverage.
    The point-decimation phase is fixed by the original recording ordinal.
    """
    f = config["features"]
    flags = effective_sensor_flags(config)
    static_used = flags["include_vedba"] or bool(f.get("include_pose"))
    source_hz, hz = float(config["sampling_hz"]), float(f["target_hz"])
    factor = round(source_hz / hz)
    n, stride = round(f["window_seconds"] * hz), round(f["stride_seconds"] * hz)
    nraw = round(f["window_seconds"] * source_hz)
    spec = feature_spec(config)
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
                import warnings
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
            bout_ids = []
            raw_bouts, raw_labels = run["_bout"].to_numpy(dtype=str), run["_label"].to_numpy(dtype=str)
            for rs, label in zip(raw_starts, labels):
                selected = raw_bouts[rs:rs+nraw][raw_labels[rs:rs+nraw] == label]
                bout_ids.append(json.dumps(np.unique(selected).tolist(), separators=(",", ":")))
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

