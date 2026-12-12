"""Fixed, sensor-only offline context on the reconstructed elapsed-time clock.

Inputs are a *single continuous run from an already assigned partition*. This
module has no label, bout, animal or split-selection input. Each sample is held
constant over its reconstructed [start, end) interval. Duration weights make a
complete source second contribute one second, irrespective of its row count.

Directional integrals use prefix sums. Moments use a vectorised range tree of
weighted central moments, rather than subtracting two large raw second moments.
Each node represents only its own samples; anchored means also protect variance
from cancellation for large sensor offsets. No other run or out-of-query sample
is a reference for a returned moment.
"""
from __future__ import annotations

import numpy as np


CONTEXT_SECONDS = (3, 10, 30)
VECTOR_NORM_EPS = 1e-12
CONTEXT_STATISTICS = (
    "vedba_mean", "vedba_std", "acc_magnitude_mean", "acc_magnitude_std",
    "acc_vector_rms", "mag_magnitude_mean", "mag_magnitude_std", "mag_vector_rms",
    "acc_direction_dispersion", "mag_direction_dispersion", "acc_center_angle",
    "mag_center_angle", "acc_half_angle", "mag_half_angle", "vedba_half_change",
)
CONTRAST_STATISTICS = (
    "vedba_mean", "vedba_std", "acc_vector_rms",
    "acc_direction_dispersion", "mag_direction_dispersion",
)


def context_config_errors(config: dict) -> list[str]:
    """Fail closed when the optional fixed feature schema is not supported."""
    f = config["features"]
    mode = f.get("multitemporal", "off")
    if mode not in ("off", "context_v1"):
        return ["features.multitemporal must be 'off' or 'context_v1'."]
    if mode == "off":
        return []
    errors = []
    if config.get("timestamp_policy") not in {"uniform_within_second", "exact_elapsed"}:
        errors.append("context_v1 requires uniform_within_second or exact_elapsed timing; sample-count clocks are not supported by this preset.")
    if config.get("validation", {}).get("strategy") != "leave_one_animal_out":
        errors.append("context_v1 requires leave_one_animal_out validation with animal-grouped inner folds; temporal validation is not supported.")
    if f.get("feature_set") != "combined" or not f.get("include_magnetometer", True) or not f.get("include_vedba", True) or f.get("include_pose", False):
        errors.append("context_v1 requires the unchanged combined 49-feature baseline with magnetometer and VeDBA enabled and include_pose=false.")
    if f.get("transition_policy") != "drop":
        errors.append("context_v1 requires transition_policy='drop' for the one-second center targets; context itself never uses labels.")
    try:
        if float(f["window_seconds"]) != 1 or float(f["stride_seconds"]) != 1:
            errors.append("context_v1 requires window_seconds=stride_seconds=1; it retains the baseline center windows.")
        if float(f["target_hz"]) != float(config["sampling_hz"]):
            errors.append("context_v1 requires target_hz=sampling_hz: all source rows must be retained, without row thinning.")
    except (KeyError, TypeError, ValueError, OverflowError):
        errors.append("context_v1 requires valid numeric one-second window/stride and matching source/target settings.")
    return errors


def context_feature_spec(config: dict) -> list[dict]:
    """55 named additions, with their weighting and undefined-value rules."""
    f = config["features"]
    if f.get("multitemporal", "off") == "off":
        return []
    errors = context_config_errors(config)
    if errors:
        raise ValueError("; ".join(errors))
    formulas = {
        "vedba_mean": "duration-weighted mean of baseline-derived VeDBA",
        "vedba_std": "duration-weighted population standard deviation of baseline-derived VeDBA (ddof=0)",
        "acc_magnitude_mean": "duration-weighted mean of norm(filtered acceleration vector)",
        "acc_magnitude_std": "duration-weighted population standard deviation of norm(filtered acceleration vector) (ddof=0)",
        "acc_vector_rms": "sqrt(sum of duration-weighted population variances of the three filtered acceleration axes))",
        "mag_magnitude_mean": "duration-weighted mean of norm(filtered magnetic vector)",
        "mag_magnitude_std": "duration-weighted population standard deviation of norm(filtered magnetic vector) (ddof=0)",
        "mag_vector_rms": "sqrt(sum of duration-weighted population variances of the three filtered magnetic axes))",
        "acc_direction_dispersion": "1 - norm(duration-weighted mean of acceleration unit vectors); omit vectors with norm <= 1e-12",
        "mag_direction_dispersion": "1 - norm(duration-weighted mean of magnetic unit vectors); omit vectors with norm <= 1e-12",
        "acc_center_angle": "angle in degrees between duration-weighted mean acceleration vectors in the one-second center and context",
        "mag_center_angle": "angle in degrees between duration-weighted mean magnetic vectors in the one-second center and context",
        "acc_half_angle": "angle in degrees between duration-weighted mean acceleration vectors before/after the original center midpoint",
        "mag_half_angle": "angle in degrees between duration-weighted mean magnetic vectors before/after the original center midpoint",
        "vedba_half_change": "duration-weighted mean VeDBA after minus before the original center midpoint",
    }
    metadata = config.get("metadata", {})
    result = []
    def descriptor(name, statistic, width, formula):
        family = "magnetometry" if statistic.startswith("mag_") else "VeDBA" if statistic.startswith("vedba_") else "acceleration"
        units = ("degrees" if statistic.endswith("_angle") else "dimensionless" if statistic.endswith("_dispersion") else
                 metadata.get("magnetometer_units" if family == "magnetometry" else "acceleration_units", "input sensor units"))
        return {"feature": name, "source": "multitemporal_" + statistic, "family": family,
            "units": units, "formula": formula, "multitemporal": "context_v1", "window_seconds": width,
            "center_window_seconds": 1.0, "stride_seconds": 1.0,
            "samples_per_window": "variable; duration-weighted elapsed-time sample intervals",
            "minimum_samples_for_statistic": 1, "acquisition_hz": config["sampling_hz"], "processed_hz": f["target_hz"],
            "frequency_basis": ("Recorded subsecond timestamps; sample intervals end at the next recorded sample, with a disclosed final-sample interval estimate. No spectral feature is part of context_v1." if config.get("timestamp_policy") == "exact_elapsed" else "No verified physical sample rate or spectral-frequency feature; equal source-second duration weighting on an assumed clock."),
            "smoothing_samples": f["smoothing_samples"], "smoothing_polyorder": f["smoothing_polyorder"],
            "smoothing_time_basis": "unchanged baseline sample-index SG; variable physical duration",
            "static_window_seconds": f["static_window_seconds"] if family == "VeDBA" else 0,
            "include_magnetometer": True, "include_vedba": True,
            "missing_rule": "Clip context to the continuous partition-local run. Empty halves and angles with a mean-vector norm <= 1e-12 are NaN. Zero-norm samples are omitted only from unit-vector dispersion; no valid directions means NaN. Never zero-fill an undefined direction. Training-only column selection and imputation remain unchanged.",
            "derivation": "Centered OFFLINE sensor context, including neighboring mixed-label windows. Split halves at the original center midpoint even after clipping. Sensor-vector direction is not calibrated anatomical posture or true heading. Coverage and support are metadata, never predictors."}
    for width in CONTEXT_SECONDS:
        for statistic in CONTEXT_STATISTICS:
            result.append(descriptor(f"ctx_{width}s__{statistic}", statistic, width, formulas[statistic]))
    for width in (10, 30):
        for statistic in CONTRAST_STATISTICS:
            result.append(descriptor(f"ctx_3s_minus_{width}s__{statistic}", statistic, width,
                                     f"3-second {statistic} minus {width}-second {statistic}; signed difference of the same weighted statistic"))
    return result


class _DurationMoments:
    """Numerically stable, duration-weighted moments for many interval queries.

    Tree means are offsets relative to a sample *inside that node*. Combining
    nodes uses the difference of these anchors before adding their small mean
    offsets. A 1e12 constant offset therefore cannot erase a variance of one.
    The two edge samples get exactly their overlap duration, while whole interior
    samples are queried in O(log n) vectorised tree levels.
    """
    def __init__(self, starts, ends, values):
        self.starts, self.ends = starts, ends
        self.values = np.asarray(values, dtype=float)
        n, channels = self.values.shape
        self.size = 1 << (n-1).bit_length()
        self.weights = np.zeros(2*self.size)
        self.anchor = np.zeros(2*self.size, dtype=np.int64)
        self.offset = np.zeros((2*self.size, channels))
        self.m2 = np.zeros_like(self.offset)
        leaves = slice(self.size, self.size+n)
        self.weights[leaves] = (ends-starts)/1e9
        self.anchor[leaves] = np.arange(n)
        level = self.size // 2
        while level:
            parent = np.arange(level, 2*level)
            left, right = 2*parent, 2*parent+1
            a, b = self.weights[left], self.weights[right]
            total = a+b
            ratio = np.divide(b, total, out=np.zeros_like(b), where=total > 0)
            delta = ((self.values[self.anchor[right]]-self.values[self.anchor[left]]) +
                     (self.offset[right]-self.offset[left]))
            self.weights[parent] = total
            self.anchor[parent] = self.anchor[left]
            self.offset[parent] = self.offset[left]+delta*ratio[:,None]
            self.m2[parent] = self.m2[left]+self.m2[right]+delta**2*(a*ratio)[:,None]
            empty_left = a == 0
            if empty_left.any():
                self.anchor[parent[empty_left]] = self.anchor[right[empty_left]]
                self.offset[parent[empty_left]] = self.offset[right[empty_left]]
            level //= 2

    def query(self, left_ns, right_ns):
        left_ns = np.clip(np.asarray(left_ns, dtype=np.int64), self.starts[0], self.ends[-1])
        right_ns = np.clip(np.asarray(right_ns, dtype=np.int64), self.starts[0], self.ends[-1])
        if left_ns.shape != right_ns.shape or left_ns.ndim != 1:
            raise ValueError("Context interval arrays must be equally sized one-dimensional arrays.")
        n = len(left_ns)
        weight = np.zeros(n)
        anchor = np.zeros(n, dtype=np.int64)
        offset = np.zeros((n, self.values.shape[1]))
        m2 = np.zeros_like(offset)
        valid = right_ns > left_ns
        first = np.minimum(np.searchsorted(self.ends, left_ns, side="right"), len(self.starts)-1)
        last = np.maximum(0, np.searchsorted(self.starts, right_ns, side="left")-1)

        def merge(indices, extra_weight, extra_anchor, extra_offset, extra_m2):
            if not len(indices):
                return
            total = weight[indices]+extra_weight
            ratio = np.divide(extra_weight, total, out=np.zeros_like(extra_weight), where=total > 0)
            delta = ((self.values[extra_anchor]-self.values[anchor[indices]]) +
                     (extra_offset-offset[indices]))
            empty = weight[indices] == 0
            m2[indices] += extra_m2+delta**2*(weight[indices]*ratio)[:,None]
            offset[indices] += delta*ratio[:,None]
            if empty.any():
                anchor[indices[empty]] = extra_anchor[empty]
                offset[indices[empty]] = np.broadcast_to(extra_offset, (len(indices), self.values.shape[1]))[empty]
            weight[indices] = total

        # Only complete interior sample intervals go through the tree.
        left = np.where(valid, first+1, 0)+self.size
        right = np.where(valid, np.maximum(first+1, last), 0)+self.size
        while np.any(left < right):
            selected = np.flatnonzero((left < right) & ((left & 1) == 1))
            nodes = left[selected]
            merge(selected, self.weights[nodes], self.anchor[nodes], self.offset[nodes], self.m2[nodes])
            left[selected] += 1
            selected = np.flatnonzero((left < right) & ((right & 1) == 1))
            right[selected] -= 1
            nodes = right[selected]
            merge(selected, self.weights[nodes], self.anchor[nodes], self.offset[nodes], self.m2[nodes])
            left //= 2
            right //= 2
        selected = np.flatnonzero(valid)
        edge_weight = (np.minimum(right_ns[selected], self.ends[first[selected]])-left_ns[selected])/1e9
        merge(selected, edge_weight, first[selected], np.zeros((len(selected), self.values.shape[1])), 0)
        selected = np.flatnonzero(valid & (last > first))
        edge_weight = (right_ns[selected]-np.maximum(left_ns[selected], self.starts[last[selected]]))/1e9
        merge(selected, edge_weight, last[selected], np.zeros((len(selected), self.values.shape[1])), 0)
        mean = self.values[anchor]+offset
        variance = np.divide(m2, weight[:,None], out=np.full_like(m2, np.nan), where=weight[:,None] > 0)
        mean[weight == 0] = np.nan
        return mean, np.maximum(variance, 0), weight


class _DurationIntegral:
    """Piecewise-constant weighted integral, including fractional edge samples."""
    def __init__(self, starts, ends, values):
        self.starts, self.ends, self.values = starts, ends, values
        self.prefix = np.vstack([np.zeros((1, values.shape[1])), np.cumsum(values*((ends-starts)/1e9)[:,None], axis=0)])

    def at(self, times):
        times = np.clip(np.asarray(times, dtype=np.int64), self.starts[0], self.ends[-1])
        index = np.clip(np.searchsorted(self.starts, times, side="right")-1, 0, len(self.starts)-1)
        return self.prefix[index]+self.values[index]*((times-self.starts[index])/1e9)[:,None]

    def query(self, left, right):
        return self.at(right)-self.at(left)


def _vector_angles(first, second):
    a, b = np.linalg.norm(first, axis=1), np.linalg.norm(second, axis=1)
    valid = (a > VECTOR_NORM_EPS) & (b > VECTOR_NORM_EPS)
    result = np.full(len(first), np.nan)
    if valid.any():
        x, y = first[valid]/a[valid,None], second[valid]/b[valid,None]
        result[valid] = np.degrees(np.arctan2(np.linalg.norm(np.cross(x, y), axis=1), np.sum(x*y, axis=1)))
    return result


def build_context_features(sample_starts, sample_ends, acceleration, magnetometry,
                           vedba, window_starts, window_ends):
    """Return predictor arrays, coverage metadata, and sensor support indices.

    Context support indices refer to the supplied *filtered/derived* signals.
    The caller must add the corresponding SG/static raw-row support. Arrays are
    the only inputs: annotation changes cannot change context predictors.
    """
    starts, ends = np.asarray(sample_starts, dtype=np.int64), np.asarray(sample_ends, dtype=np.int64)
    acc, mag, vedba = np.asarray(acceleration, dtype=float), np.asarray(magnetometry, dtype=float), np.asarray(vedba, dtype=float)
    center_starts, center_ends = np.asarray(window_starts, dtype=np.int64), np.asarray(window_ends, dtype=np.int64)
    if starts.ndim != 1 or not len(starts) or ends.shape != starts.shape or acc.shape != (len(starts), 3) or mag.shape != acc.shape or vedba.shape != starts.shape:
        raise ValueError("Context signals and reconstructed intervals have inconsistent shapes.")
    if np.any(ends <= starts) or np.any(starts[1:] != ends[:-1]):
        raise ValueError("Context requires one continuous reconstructed run; gaps, overlaps and missing intervals must split runs first.")
    if center_starts.ndim != 1 or center_starts.shape != center_ends.shape or np.any(center_ends-center_starts != 1_000_000_000):
        raise ValueError("context_v1 requires one-second center intervals.")
    if np.any(center_starts < starts[0]) or np.any(center_ends > ends[-1]):
        raise ValueError("A center interval is outside its assigned continuous run.")
    if not (np.isfinite(acc).all() and np.isfinite(mag).all() and np.isfinite(vedba).all()):
        raise ValueError("Context signals must be finite before feature construction.")
    acc_norm, mag_norm = np.linalg.norm(acc, axis=1), np.linalg.norm(mag, axis=1)
    moments = _DurationMoments(starts, ends, np.column_stack([vedba, acc_norm, mag_norm, acc, mag]))
    acc_valid, mag_valid = acc_norm > VECTOR_NORM_EPS, mag_norm > VECTOR_NORM_EPS
    acc_unit = np.divide(acc, acc_norm[:,None], out=np.zeros_like(acc), where=acc_valid[:,None])
    mag_unit = np.divide(mag, mag_norm[:,None], out=np.zeros_like(mag), where=mag_valid[:,None])
    directions = _DurationIntegral(starts, ends, np.column_stack([acc_unit, mag_unit, acc_valid, mag_valid]))
    center_mean, _, _ = moments.query(center_starts, center_ends)
    midpoint = center_starts+(center_ends-center_starts)//2
    features, metadata = {}, {}
    support_first = np.full(len(midpoint), len(starts)-1, dtype=np.int64)
    support_last = np.zeros(len(midpoint), dtype=np.int64)
    for width in CONTEXT_SECONDS:
        half_ns = width*1_000_000_000//2
        left, right = np.maximum(starts[0], midpoint-half_ns), np.minimum(ends[-1], midpoint+half_ns)
        mean, variance, _ = moments.query(left, right)
        early, _, _ = moments.query(left, midpoint)
        late, _, _ = moments.query(midpoint, right)
        integrals = directions.query(left, right)
        dispersion = []
        for columns, weight_column in [(slice(0,3), 6), (slice(3,6), 7)]:
            weights = integrals[:,weight_column]
            unit_mean = np.divide(integrals[:,columns], weights[:,None], out=np.full((len(left),3), np.nan), where=weights[:,None] > 0)
            dispersion.append(np.clip(1-np.linalg.norm(unit_mean, axis=1), 0, 1))
        values = {
            "vedba_mean": mean[:,0], "vedba_std": np.sqrt(variance[:,0]),
            "acc_magnitude_mean": mean[:,1], "acc_magnitude_std": np.sqrt(variance[:,1]),
            "acc_vector_rms": np.sqrt(variance[:,3:6].sum(axis=1)),
            "mag_magnitude_mean": mean[:,2], "mag_magnitude_std": np.sqrt(variance[:,2]),
            "mag_vector_rms": np.sqrt(variance[:,6:9].sum(axis=1)),
            "acc_direction_dispersion": dispersion[0], "mag_direction_dispersion": dispersion[1],
            "acc_center_angle": _vector_angles(center_mean[:,3:6], mean[:,3:6]),
            "mag_center_angle": _vector_angles(center_mean[:,6:9], mean[:,6:9]),
            "acc_half_angle": _vector_angles(early[:,3:6], late[:,3:6]),
            "mag_half_angle": _vector_angles(early[:,6:9], late[:,6:9]),
            "vedba_half_change": late[:,0]-early[:,0],
        }
        features.update({f"ctx_{width}s__{statistic}": values[statistic] for statistic in CONTEXT_STATISTICS})
        metadata.update({f"context_{width}s_start_ns": left, f"context_{width}s_end_ns": right,
                         f"context_{width}s_seconds": (right-left)/1e9,
                         f"context_{width}s_fraction": (right-left)/(width*1e9)})
        support_first = np.minimum(support_first, np.searchsorted(ends, left, side="right"))
        support_last = np.maximum(support_last, np.searchsorted(starts, right, side="left")-1)
    for width in (10, 30):
        for statistic in CONTRAST_STATISTICS:
            features[f"ctx_3s_minus_{width}s__{statistic}"] = features[f"ctx_3s__{statistic}"]-features[f"ctx_{width}s__{statistic}"]
    return features, metadata, support_first, support_last


def context_diagnostics(meta, config=None) -> dict:
    """Coverage audit, deliberately separate from the feature matrix."""
    coverage = {}
    for width in CONTEXT_SECONDS:
        values = meta.get(f"context_{width}s_seconds")
        coverage[str(width)] = {"nominal_seconds": width,
            "windows": len(values) if values is not None else 0,
            "clipped_windows": int((values < width).sum()) if values is not None else 0,
            "minimum_seconds": float(values.min()) if values is not None and len(values) else None,
            "mean_seconds": float(values.mean()) if values is not None and len(values) else None}
    recorded_time = (config or {}).get("timestamp_policy") == "exact_elapsed"
    if config is None and "timestamp_policy" in meta:
        recorded_time = bool(len(meta) and meta["timestamp_policy"].eq("exact_elapsed").all())
    return {"mode": "context_v1", "additional_feature_count": 55, "total_feature_count": 104,
        "context_seconds": list(CONTEXT_SECONDS), "coverage": coverage, "offline_centered": True,
        "weighting": ("Recorded sample-interval overlap duration. Each interval ends at the next recorded sample; the final sample uses the continuous segment's median spacing, or the nominal interval for a singleton. Population standard deviations (ddof=0)." if recorded_time else
                      "Reconstructed interval overlap duration; each complete source second totals one second, independently of row count. Population standard deviations (ddof=0)."),
        "support": "Context and all contributing baseline SG/static support are clipped within the assigned continuous raw run. Mixed-label neighbors contribute sensors; labels and bouts never define context.",
        "direction_rule": "Sensor-vector directions only; norm <= 1e-12 is undefined for directions/angles. No calibrated anatomical posture or true heading.",
        "eligibility": "All baseline-eligible one-second centers are retained; boundary coverage and support are metadata only, never predictors."}
