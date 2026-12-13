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

from .feature_parallel import bounded_map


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


def context_widths(features):
    """The short arm also omits every contrast depending on the 30-s window."""
    maximum = features.get("context_max_seconds", 30)
    if maximum not in (10, 30):
        raise ValueError("features.context_max_seconds must be 10 or 30.")
    return tuple(width for width in CONTEXT_SECONDS if width <= maximum)


def context_width_text(features):
    return "3- and 10-second" if context_widths(features)[-1] == 10 else "3-, 10- and 30-second"


def _statistics(names, with_mag):
    return [s for s in names if with_mag or not s.startswith("mag_")]


def context_config_errors(config: dict) -> list[str]:
    """Fail closed when the optional fixed feature schema is not supported."""
    f = config["features"]
    mode = f.get("multitemporal", "off")
    if mode not in ("off", "context_v1"):
        return ["features.multitemporal must be 'off' or 'context_v1'."]
    if f.get("context_max_seconds", 30) not in (10, 30):
        return ["features.context_max_seconds must be 10 or 30."]
    if any(not isinstance(f.get(key, False), bool) for key in ("relative_posture", "raw_gait")):
        return ["features.relative_posture and features.raw_gait must be booleans."]
    if f.get("relative_posture") or f.get("raw_gait"):
        if (mode != "context_v1" or f.get("motion") != "motion_v1"
                or f.get("motion_source", "filtered") != "filtered"
                or config.get("timestamp_policy") != "exact_elapsed"):
            return ["Relative posture and gait require exact_elapsed and filtered motion_v1 with context_v1."]
        if f.get("raw_gait") and config.get("input_stage") != "raw":
            return ["features.raw_gait requires input_stage=raw."]
    if f.get("context_max_seconds") == 10 and (mode == "off" or config.get("timestamp_policy") != "exact_elapsed"):
        return ["The short context requires context_v1 and exact_elapsed."]
    if mode == "off":
        return []
    errors = []
    if config.get("timestamp_policy") not in {"uniform_within_second", "exact_elapsed"}:
        errors.append("context_v1 requires uniform_within_second or exact_elapsed timing; sample-count clocks are not supported by this preset.")
    if config.get("validation", {}).get("strategy") != "leave_one_animal_out":
        errors.append("context_v1 requires leave_one_animal_out validation with animal-grouped inner folds; temporal validation is not supported.")
    if f.get("feature_set") != "combined" or not f.get("include_vedba", True) or f.get("include_pose", False):
        errors.append("context_v1 requires combined features with derived VeDBA and include_pose=false.")
    if not f.get("include_magnetometer", True) and config.get("timestamp_policy") != "exact_elapsed":
        errors.append("The context magnetometer ablation requires exact_elapsed.")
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
    """Duration-weighted additions for the selected scales and sensors."""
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
    with_mag = f.get("include_magnetometer", True)
    widths = context_widths(f)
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
            "include_magnetometer": with_mag, "include_vedba": True,
            "missing_rule": "Clip context to the continuous partition-local run. Empty halves and angles with a mean-vector norm <= 1e-12 are NaN. Zero-norm samples are omitted only from unit-vector dispersion; no valid directions means NaN. Never zero-fill an undefined direction. Training-only column selection and imputation remain unchanged.",
            "derivation": "Centered OFFLINE sensor context, including neighboring mixed-label windows. Split halves at the original center midpoint even after clipping. Sensor-vector direction is not calibrated anatomical posture or true heading. Coverage and support are metadata, never predictors."}
    for width in widths:
        for statistic in _statistics(CONTEXT_STATISTICS, with_mag):
            result.append(descriptor(f"ctx_{width}s__{statistic}", statistic, width, formulas[statistic]))
    for width in widths[1:]:
        for statistic in _statistics(CONTRAST_STATISTICS, with_mag):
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
        occupied = n
        while level:
            # Valid leaves occupy a contiguous prefix. Read its alternating
            # children through views and leave the padded tail zero-initialized.
            occupied = (occupied + 1) // 2
            parent = slice(level, level + occupied)
            stop = 2 * (level + occupied)
            left = slice(2 * level, stop, 2)
            right = slice(2 * level + 1, stop, 2)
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
                np.copyto(self.anchor[parent], self.anchor[right], where=empty_left)
                np.copyto(self.offset[parent], self.offset[right], where=empty_left[:, None])
            level //= 2

    def query(self, left_ns, right_ns, *, include_variance=True):
        left_ns = np.clip(np.asarray(left_ns, dtype=np.int64), self.starts[0], self.ends[-1])
        right_ns = np.clip(np.asarray(right_ns, dtype=np.int64), self.starts[0], self.ends[-1])
        if left_ns.shape != right_ns.shape or left_ns.ndim != 1:
            raise ValueError("Context interval arrays must be equally sized one-dimensional arrays.")
        n = len(left_ns)
        weight = np.zeros(n)
        anchor = np.zeros(n, dtype=np.int64)
        offset = np.zeros((n, self.values.shape[1]))
        m2 = np.zeros_like(offset) if include_variance else None
        valid = right_ns > left_ns
        first = np.minimum(np.searchsorted(self.ends, left_ns, side="right"), len(self.starts)-1)
        last = np.maximum(0, np.searchsorted(self.starts, right_ns, side="left")-1)

        def merge(indices, extra_weight, extra_anchor, extra_offset, extra_m2):
            if not len(indices):
                return
            old_weight = weight[indices]
            total = old_weight+extra_weight
            ratio = np.divide(extra_weight, total, out=np.zeros_like(extra_weight), where=total > 0)
            delta = ((self.values[extra_anchor]-self.values[anchor[indices]]) +
                     (extra_offset-offset[indices]))
            empty = old_weight == 0
            if include_variance:
                m2[indices] += extra_m2+delta**2*(old_weight*ratio)[:,None]
            offset[indices] += delta*ratio[:,None]
            if empty.any():
                anchor[indices[empty]] = extra_anchor[empty]
                offset[indices[empty]] = np.broadcast_to(extra_offset, (len(indices), self.values.shape[1]))[empty]
            weight[indices] = total

        def merge_nodes(selected, nodes):
            if len(selected):
                merge(selected, self.weights[nodes], self.anchor[nodes], self.offset[nodes],
                      self.m2[nodes] if include_variance else None)

        # Only complete interior sample intervals go through the tree.
        left = np.where(valid, first+1, 0)+self.size
        right = np.where(valid, np.maximum(first+1, last), 0)+self.size
        while np.any(left < right):
            selected = np.flatnonzero((left < right) & ((left & 1) == 1))
            nodes = left[selected]
            merge_nodes(selected, nodes)
            left[selected] += 1
            selected = np.flatnonzero((left < right) & ((right & 1) == 1))
            right[selected] -= 1
            nodes = right[selected]
            merge_nodes(selected, nodes)
            left //= 2
            right //= 2
        selected = np.flatnonzero(valid)
        edge_weight = (np.minimum(right_ns[selected], self.ends[first[selected]])-left_ns[selected])/1e9
        merge(selected, edge_weight, first[selected], 0., 0.)
        selected = np.flatnonzero(valid & (last > first))
        edge_weight = (right_ns[selected]-np.maximum(left_ns[selected], self.starts[last[selected]]))/1e9
        merge(selected, edge_weight, last[selected], 0., 0.)
        mean = self.values[anchor]+offset
        mean[weight == 0] = np.nan
        if not include_variance:
            return mean, None, weight
        variance = np.divide(m2, weight[:,None], out=np.full_like(m2, np.nan), where=weight[:,None] > 0)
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
                           vedba, window_starts, window_ends, *, widths=CONTEXT_SECONDS, workers=1, check_cancel=None):
    """Return predictor arrays, coverage metadata, and sensor support indices.

    Context support indices refer to the supplied *filtered/derived* signals.
    The caller must add the corresponding SG/static raw-row support. Arrays are
    the only inputs: annotation changes cannot change context predictors.
    """
    starts, ends = np.asarray(sample_starts, dtype=np.int64), np.asarray(sample_ends, dtype=np.int64)
    acc, vedba = np.asarray(acceleration, dtype=float), np.asarray(vedba, dtype=float)
    with_mag = magnetometry is not None
    mag = np.asarray(magnetometry, dtype=float) if with_mag else None
    center_starts, center_ends = np.asarray(window_starts, dtype=np.int64), np.asarray(window_ends, dtype=np.int64)
    if starts.ndim != 1 or not len(starts) or ends.shape != starts.shape or acc.shape != (len(starts), 3) or (with_mag and mag.shape != acc.shape) or vedba.shape != starts.shape:
        raise ValueError("Context signals and reconstructed intervals have inconsistent shapes.")
    if np.any(ends <= starts) or np.any(starts[1:] != ends[:-1]):
        raise ValueError("Context requires one continuous reconstructed run; gaps, overlaps and missing intervals must split runs first.")
    if center_starts.ndim != 1 or center_starts.shape != center_ends.shape or np.any(center_ends-center_starts != 1_000_000_000):
        raise ValueError("context_v1 requires one-second center intervals.")
    if np.any(center_starts < starts[0]) or np.any(center_ends > ends[-1]):
        raise ValueError("A center interval is outside its assigned continuous run.")
    if not (np.isfinite(acc).all() and (not with_mag or np.isfinite(mag).all()) and np.isfinite(vedba).all()):
        raise ValueError("Context signals must be finite before feature construction.")
    # In the ablation the tree has no magnetic channels, including placeholders.
    vectors = [acc, mag] if with_mag else [acc]
    norms = [np.linalg.norm(x, axis=1) for x in vectors]
    valid = [length > VECTOR_NORM_EPS for length in norms]
    units = [np.divide(x, n[:, None], out=np.zeros_like(x), where=ok[:, None])
             for x, n, ok in zip(vectors, norms, valid)]
    moments = _DurationMoments(starts, ends, np.column_stack([vedba, *norms, *vectors]))
    directions = _DurationIntegral(starts, ends, np.column_stack([*units, *valid]))
    def summarize(span):
        return _context_block(starts, ends, moments, directions, center_starts[span], center_ends[span],
                              with_mag, widths)

    # All blocks share the single run's central-moment tree and integrals.
    # Only independent target windows are scheduled, preserving every query's
    # numerical reduction order even at recording or annotation boundaries.
    count = len(center_starts)
    workers = min(workers, max(1, count // 2048))
    if workers <= 1:
        return summarize(slice(None))
    block_size = min(4096, (count + workers - 1) // workers)
    spans = [slice(start, min(start + block_size, count)) for start in range(0, count, block_size)]
    features, metadata = {}, {}
    support_first = np.empty(count, dtype=np.int64)
    support_last = np.empty(count, dtype=np.int64)
    for span, block in zip(spans, bounded_map(summarize, spans, workers)):
        if check_cancel:
            check_cancel()
        for target, columns in ((features, block[0]), (metadata, block[1])):
            for key, values in columns.items():
                if key not in target:
                    target[key] = np.empty(count, dtype=values.dtype)
                target[key][span] = values
        support_first[span], support_last[span] = block[2:]
    return features, metadata, support_first, support_last


def _context_block(starts, ends, moments, directions, center_starts, center_ends, with_mag, widths):
    vector_count = 2 if with_mag else 1
    center_mean, _, _ = moments.query(center_starts, center_ends, include_variance=False)
    midpoint = center_starts+(center_ends-center_starts)//2
    features, metadata = {}, {}
    support_first = np.full(len(midpoint), len(starts)-1, dtype=np.int64)
    support_last = np.zeros(len(midpoint), dtype=np.int64)
    for width in widths:
        half_ns = width*1_000_000_000//2
        left, right = np.maximum(starts[0], midpoint-half_ns), np.minimum(ends[-1], midpoint+half_ns)
        mean, variance, _ = moments.query(left, right)
        early, _, _ = moments.query(left, midpoint, include_variance=False)
        late, _, _ = moments.query(midpoint, right, include_variance=False)
        integrals = directions.query(left, right)
        values = {
            "vedba_mean": mean[:,0], "vedba_std": np.sqrt(variance[:,0]),
            "vedba_half_change": late[:,0]-early[:,0],
        }
        for i, sensor in enumerate(("acc", "mag") if with_mag else ("acc",)):
            weights = integrals[:, 3*vector_count+i]
            unit_mean = np.divide(integrals[:, 3*i:3*i+3], weights[:, None],
                                  out=np.full((len(left), 3), np.nan), where=weights[:, None] > 0)
            offset = 1 + vector_count + 3*i
            axes = slice(offset, offset + 3)
            values.update({
                sensor+"_magnitude_mean": mean[:, i+1],
                sensor+"_magnitude_std": np.sqrt(variance[:, i+1]),
                sensor+"_vector_rms": np.sqrt(variance[:, axes].sum(axis=1)),
                sensor+"_direction_dispersion": np.clip(1-np.linalg.norm(unit_mean, axis=1), 0, 1),
                sensor+"_center_angle": _vector_angles(center_mean[:, axes], mean[:, axes]),
                sensor+"_half_angle": _vector_angles(early[:, axes], late[:, axes]),
            })
        features.update({f"ctx_{width}s__{s}": values[s] for s in _statistics(CONTEXT_STATISTICS, with_mag)})
        metadata.update({f"context_{width}s_start_ns": left, f"context_{width}s_end_ns": right,
                         f"context_{width}s_seconds": (right-left)/1e9,
                         f"context_{width}s_fraction": (right-left)/(width*1e9)})
        support_first = np.minimum(support_first, np.searchsorted(ends, left, side="right"))
        support_last = np.maximum(support_last, np.searchsorted(starts, right, side="left")-1)
    for width in widths[1:]:
        for statistic in _statistics(CONTRAST_STATISTICS, with_mag):
            features[f"ctx_3s_minus_{width}s__{statistic}"] = features[f"ctx_3s__{statistic}"]-features[f"ctx_{width}s__{statistic}"]
    return features, metadata, support_first, support_last


def context_diagnostics(meta, config=None) -> dict:
    """Coverage audit, deliberately separate from the feature matrix."""
    coverage = {}
    f = (config or {}).get("features", {})
    widths = context_widths(f)
    with_mag = f.get("include_magnetometer", True)
    n_context = (len(_statistics(CONTEXT_STATISTICS, with_mag))*len(widths)
                 + len(_statistics(CONTRAST_STATISTICS, with_mag))*(len(widths)-1))
    for width in widths:
        values = meta.get(f"context_{width}s_seconds")
        coverage[str(width)] = {"nominal_seconds": width,
            "windows": len(values) if values is not None else 0,
            "clipped_windows": int((values < width).sum()) if values is not None else 0,
            "minimum_seconds": float(values.min()) if values is not None and len(values) else None,
            "mean_seconds": float(values.mean()) if values is not None and len(values) else None}
    recorded_time = (config or {}).get("timestamp_policy") == "exact_elapsed"
    if config is None and "timestamp_policy" in meta:
        recorded_time = bool(len(meta) and meta["timestamp_policy"].eq("exact_elapsed").all())
    return {"mode": "context_v1", "additional_feature_count": n_context,
        "total_feature_count": (49 if with_mag else 28) + n_context,
        "context_seconds": list(widths), "coverage": coverage, "offline_centered": True,
        "weighting": ("Recorded sample-interval overlap duration. Each interval ends at the next recorded sample; the final sample uses the continuous segment's median spacing, or the nominal interval for a singleton. Population standard deviations (ddof=0)." if recorded_time else
                      "Reconstructed interval overlap duration; each complete source second totals one second, independently of row count. Population standard deviations (ddof=0)."),
        "support": "Context and all contributing baseline SG/static support are clipped within the assigned continuous raw run. Mixed-label neighbors contribute sensors; labels and bouts never define context.",
        "direction_rule": "Sensor-vector directions only; norm <= 1e-12 is undefined for directions/angles. No calibrated anatomical posture or true heading.",
        "eligibility": "All baseline-eligible one-second centers are retained; boundary coverage and support are metadata only, never predictors."}
