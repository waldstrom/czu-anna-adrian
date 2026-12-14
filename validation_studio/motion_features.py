"""Compact motion and sensor-direction features on recorded elapsed time.

No behavior labels, animal identifiers or coverage values enter these predictors.
The fixed windows are centered offline. Spectral summaries use explicit 10-Hz
linear interpolation inside a continuous raw partition, never across a gap.
They describe the exported timestamped signal, not a verified gait frequency.
"""
from __future__ import annotations

import numpy as np

from .feature_parallel import bounded_map
from .multitemporal_features import _vector_angles

MOTION_WIDTHS = (1, 3, 10)
MOTION_STATISTICS = (
    "acc_magnitude_iqr", "acc_burst_p95", "acc_magnitude_range", "acc_magnitude_cv",
    "dynamic_rms", "dynamic_crest", "jerk_rms", "jerk_p95",
    "direction_turn_mean", "direction_turn_p95",
)
PERIODIC_STATISTICS = ("periodicity_strength", "dominant_frequency")
STATIC_STATISTICS = ("static_direction_dispersion", "static_vector_rms")
POSTURE = {
    "center_deviation": ("degrees", "angle between mean static unit direction in the 1-s center and the average of the two flanking means, excluding that center"),
    "flank_turn": ("degrees", "angle between mean static unit directions before and after the 1-s center, excluding that center"),
    "static_dispersion": ("dimensionless", "one minus norm of the mean static unit direction"),
    "parallel_energy_share": ("dimensionless", "sum of squared projections of filtered dynamic acceleration onto the local static unit direction divided by total dynamic energy, using valid directions"),
}
GAIT = {
    "peak_jerk": ("acceleration units/second", "maximum norm of successive raw acceleration differences divided by timestamp spacing inside the interval"),
    "dynamic_peak": ("acceleration units", "maximum norm of raw acceleration minus filtered static estimate"),
    "sg_residual_rms": ("acceleration units", "root mean square norm of raw minus SG-filtered acceleration"),
    "peak_excess": ("acceleration units", "maximum minus median of raw acceleration magnitude"),
}
GAIT_SPECTRUM = {
    "dominant_frequency": ("Hz", "frequency of peak summed raw-axis spectral power in the eligible band"),
    "upper_band_share": ("dimensionless", "fraction of eligible summed raw-axis spectral power at frequencies >=2 Hz"),
}


def _extensions(f, width):
    """Enabled extra statistics, shared by the dictionary and the extractor."""
    if f.get("relative_posture") and width in (3, 10):
        yield "posture", POSTURE
    if f.get("raw_gait") and width in (1, 3):
        yield "gait", GAIT if width == 1 else {**GAIT, **GAIT_SPECTRUM}


def motion_feature_spec(config):
    mode = config["features"].get("motion", "off")
    source = config["features"].get("motion_source", "filtered")
    if source not in {"filtered", "raw"}:
        raise ValueError("features.motion_source must be filtered or raw.")
    if mode == "off":
        if source == "raw":
            raise ValueError("Raw motion_source requires motion_v1.")
        return []
    if mode != "motion_v1":
        raise ValueError("features.motion must be off or motion_v1.")
    if config.get("timestamp_policy") != "exact_elapsed" or config["features"].get("multitemporal") != "context_v1":
        raise ValueError("motion_v1 requires exact_elapsed timestamps and context_v1.")
    if source == "raw" and config.get("input_stage") != "raw":
        raise ValueError("Raw motion_source requires input_stage=raw; prior preprocessing cannot be reversed.")
    acceleration = "recorded pre-SG acceleration" if source == "raw" else "filtered acceleration"
    static_seconds = float(config["features"]["static_window_seconds"])
    formulas = {
        "acc_magnitude_iqr": f"sample 75th minus 25th percentile of norm({acceleration})",
        "acc_burst_p95": f"sample 95th percentile minus median of norm({acceleration})",
        "acc_magnitude_range": f"maximum minus minimum of norm({acceleration})",
        "acc_magnitude_cv": "population SD of acceleration magnitude divided by its mean; undefined for zero mean",
        "dynamic_rms": f"root mean square of norm({acceleration} minus its partition-local {static_seconds:g}-s static estimate)",
        "dynamic_crest": "maximum dynamic acceleration magnitude divided by its RMS; undefined for zero RMS",
        "jerk_rms": f"RMS of norm(adjacent {acceleration} difference) / actual timestamp difference in seconds",
        "jerk_p95": "sample 95th percentile of actual-time acceleration-vector difference rate",
        "direction_turn_mean": "mean adjacent static-acceleration vector angle / actual elapsed seconds",
        "direction_turn_p95": "sample 95th percentile of adjacent static-acceleration vector angle / actual elapsed seconds",
        "periodicity_strength": "largest Hann-tapered non-DC periodogram power in 0.3 to min(4,0.45/p95_native_dt) Hz divided by total non-DC power",
        "dominant_frequency": "frequency of that band maximum; explicit 10-Hz within-run linear interpolation and FFT bin resolution",
        "static_direction_dispersion": "one minus length of mean unit static-acceleration vector; undefined zero-norm directions omitted",
        "static_vector_rms": "square root of sum of population variances of the three static-acceleration axes",
    }
    result = []
    for width in MOTION_WIDTHS:
        for statistic in MOTION_STATISTICS + (PERIODIC_STATISTICS if width > 1 else STATIC_STATISTICS):
            periodic = statistic in PERIODIC_STATISTICS
            unit = ("Hz" if statistic == "dominant_frequency" else "degrees/second" if statistic.startswith("direction") else
                    "dimensionless" if statistic in {"dynamic_crest", "acc_magnitude_cv", "periodicity_strength", "static_direction_dispersion"} else
                    "acceleration units/second" if statistic.startswith("jerk") else "acceleration units")
            result.append({"feature": f"motion_{width}s__{statistic}", "source": "motion_"+statistic,
                "family": "posture" if statistic.startswith(("direction", "static")) else "acceleration", "units": unit,
                "formula": formulas[statistic], "window_seconds": width, "center_window_seconds": 1.,
                "motion": "motion_v1", "samples_per_window": "actual recorded samples",
                "motion_source": source, "acceleration_input": acceleration,
                "smoothing_samples": 1 if source == "raw" else config["features"]["smoothing_samples"],
                "static_window_seconds": static_seconds,
                "minimum_coverage_fraction": .8, "minimum_samples_for_statistic": 24 if periodic and width == 3 else 80 if periodic else 2,
                "missing_rule": "NaN below 80% physical-window coverage, insufficient samples, zero denominators or unusable directions. Periodicity requires >=80% of the uniform grid and nonzero tapered power.",
                "derivation": "Sensor-only centered offline context. Actual timestamp differences for jerk/direction rate. Static directions are sensor frame, not anatomically calibrated posture. Labels, identity and coverage are never predictors.",
                "frequency_basis": "Explicit within-run 10-Hz linear interpolation, with no extrapolation or gap crossing; tapered FFT only at3/10s, not1s." if periodic else "Recorded elapsed time; sample-distribution summaries are not duration-weighted quantiles."})
    f = config["features"]
    for width in MOTION_WIDTHS:
        for group, statistics in _extensions(f, width):
            for name, (units, formula) in statistics.items():
                spectral = name in GAIT_SPECTRUM
                filtered = group == "posture" or name in {"dynamic_peak", "sg_residual_rms"}
                result.append({
                    "feature": f"{group}_{width}s__{name}", "source": group+"_"+name,
                    "family": "posture" if group == "posture" else "acceleration",
                    "units": units, "formula": formula, "window_seconds": width,
                    "center_window_seconds": 1., "motion": "motion_v1",
                    "motion_source": "filtered" if group == "posture" else "raw+filtered" if filtered else "raw",
                    "smoothing_samples": f["smoothing_samples"] if filtered else 1,
                    "static_window_seconds": static_seconds if group == "posture" or name == "dynamic_peak" else 0,
                    "samples_per_window": "recorded samples or interpolated spectral grid",
                    "minimum_coverage_fraction": .8, "minimum_samples_for_statistic": 24 if spectral else 2,
                    "missing_rule": "NaN below 80% coverage, at zero denominators or with insufficient observations. Direction means require at least two valid directions in each relevant interval. Spectra require 24 grid points and positive band power.",
                    "derivation": "Centered offline sensor summaries invariant to a fixed rotation of all three acceleration axes. No calibration to anatomical posture or gait.",
                    "frequency_basis": ("Within-run 10-Hz linear interpolation. Sum of Hann-tapered periodogram power over three demeaned raw axes, 0.3 to min(4,0.45/p95_native_dt) Hz. Both bands required."
                                        if spectral else "Recorded samples on the elapsed-time clock.")})
    return result


def _relative_posture(times, directions, dynamic, begin, end):
    """Compute rotation-invariant summaries in blocks of equal sample count."""
    valid = np.isfinite(directions).all(axis=2)
    vectors = np.where(valid[:, :, None], directions, 0.)

    def mean(mask):
        selected = mask & valid
        total = np.sum(vectors, axis=1, where=selected[:, :, None])
        count = selected.sum(axis=1, keepdims=True)
        return np.divide(total, count, out=np.full_like(total, np.nan), where=count >= 2)

    before = mean(times < begin[:, None])
    after = mean(times >= end[:, None])
    center = mean((times >= begin[:, None]) & (times < end[:, None]))
    dispersion = 1.-np.linalg.norm(mean(valid), axis=1)
    parallel = np.sum(dynamic*vectors, axis=2)
    energy = np.sum(dynamic**2, axis=(1, 2), where=valid[:, :, None])
    share = np.divide((parallel**2).sum(axis=1), energy, out=np.full_like(energy, np.nan),
                      where=(energy > 1e-18) & (valid.sum(axis=1) >= 2))
    return {"center_deviation": _vector_angles(center, (before+after)*.5),
            "flank_turn": _vector_angles(before, after),
            "static_dispersion": np.clip(dispersion, 0, 1),
            "parallel_energy_share": np.clip(share, 0, 1)}


def _gait_spectrum(axes, frequencies, band):
    """Sum across axes *after* taking power so axis rotation preserves the spectrum."""
    y = (axes-axes.mean(axis=1, keepdims=True))*np.hanning(axes.shape[1])[None, :, None]
    power = np.sum(np.abs(np.fft.rfft(y, axis=1))**2, axis=2)[:, band]
    total = power.sum(axis=1)
    peak = frequencies[band][power.argmax(axis=1)]
    high = frequencies[band] >= 2
    share = np.divide(power[:, high].sum(axis=1), total, out=np.full_like(total, np.nan),
                      where=(total > 1e-18) & high.any() & (~high).any())
    return np.where(total > 1e-18, peak, np.nan), share


def _window_nanmean(values):
    count = np.count_nonzero(~np.isnan(values), axis=1)
    total = np.nansum(values, axis=1)
    return np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0)


def _window_p95(values):
    # np.nanpercentile(axis=1) dispatches a Python function for every row,
    # even when all samples are present. Batch windows of equal valid length.
    present = ~np.isnan(values)
    if present.all():
        return np.percentile(values, 95, axis=1)
    counts = present.sum(axis=1)
    result = np.full(len(values), np.nan)
    for count in np.unique(counts[counts > 0]):
        rows = counts == count
        samples = values[rows]
        if count != values.shape[1]:
            samples = samples[present[rows]].reshape(-1, count)
        result[rows] = np.percentile(samples, 95, axis=1)
    return result


def _window_blocks(counts, valid, workers):
    # Bound temporary sample matrices per worker, including with one long run.
    windows_per_worker = min(4096, max(512, (int(valid.sum()) + workers - 1) // workers))
    for size in np.unique(counts[valid]):
        block_size = max(1, min(windows_per_worker, 400_000 // int(size)))
        chosen = np.flatnonzero(valid & (counts == size))
        for offset in range(0, len(chosen), block_size):
            yield size, chosen[offset:offset + block_size]


def build_motion_features(times, sample_ends, acc, static, window_starts, window_ends, check_cancel=None,
                          *, relative_posture=False, raw_gait_acc=None, workers=1, grid_origin_ns=None):
    workers = max(1, int(workers))
    times = np.asarray(times, dtype=np.int64)
    sample_ends = np.asarray(sample_ends, dtype=np.int64)
    relative = (times-times[0]).astype(float)/1e9
    delta = np.diff(relative)
    if len(delta) and (delta <= 0).any():
        raise ValueError("Motion features require strictly increasing recorded sample times within a run.")
    magnitude = np.linalg.norm(acc, axis=1)
    dynamic = np.linalg.norm(acc-static, axis=1)
    jerk = np.r_[np.nan, np.linalg.norm(np.diff(acc, axis=0), axis=1)/delta]
    lengths = np.linalg.norm(static, axis=1)
    static_units = np.divide(static, lengths[:,None], out=np.full_like(static, np.nan), where=lengths[:,None]>1e-12)
    products = lengths[1:]*lengths[:-1]
    dots = np.sum(static[1:]*static[:-1], axis=1)
    cosines = np.divide(dots, products, out=np.full(len(delta), np.nan), where=products > 1e-12)
    turning = np.r_[np.nan, np.degrees(np.arccos(np.clip(cosines, -1, 1)))/delta]
    if grid_origin_ns is None:
        uniform_times = np.arange(0., relative[-1]+1e-10, .1)
    else:
        # A desktop batch can begin on an arbitrary native sample in its
        # left context. Preserve the recording's 10 Hz interpolation phase
        # without allocating a grid for earlier batches or crossing gaps.
        step = 100_000_000
        first = (grid_origin_ns - times[0]) % step
        uniform_times = np.arange(first, times[-1] - times[0] + 1, step, dtype=np.int64) / 1e9
    uniform_dynamic = np.interp(uniform_times, relative, dynamic)
    switches = {"relative_posture": relative_posture, "raw_gait": raw_gait_acc is not None}
    if raw_gait_acc is not None:
        raw_magnitude = np.linalg.norm(raw_gait_acc, axis=1)
        raw_dynamic = np.linalg.norm(raw_gait_acc-static, axis=1)
        raw_jerk = np.linalg.norm(np.diff(raw_gait_acc, axis=0), axis=1)/delta
        residual_energy = np.sum((raw_gait_acc-acc)**2, axis=1)
        uniform_axes = np.column_stack([np.interp(uniform_times, relative, axis) for axis in raw_gait_acc.T])
    freq_max = min(4., .45/float(np.percentile(delta, 95))) if len(delta) else 0.
    center = window_starts+(window_ends-window_starts)//2
    feature, metadata = {}, {}
    support_left = np.searchsorted(times, window_starts, side="left")
    support_right = np.minimum(len(times)-1, np.searchsorted(times, window_ends, side="left")-1)
    for width in MOTION_WIDTHS:
        if check_cancel:
            check_cancel()
        wanted_left, wanted_right = center-int(width*5e8), center+int(width*5e8)
        clipped_left = np.maximum(wanted_left, times[0])
        clipped_right = np.minimum(wanted_right, sample_ends[-1])
        coverage = np.maximum(0, clipped_right-clipped_left)/(width*1e9)
        left = np.searchsorted(times, clipped_left, side="left")
        right = np.searchsorted(times, clipped_right, side="left")
        count = right-left
        valid = (coverage >= .8) & (count >= 2)
        stats = MOTION_STATISTICS + (PERIODIC_STATISTICS if width > 1 else STATIC_STATISTICS)
        values = {name: np.full(len(center), np.nan) for name in stats}
        for group, additions in _extensions(switches, width):
            for name in additions:
                feature[f"{group}_{width}s__{name}"] = np.full(len(center), np.nan)

        def summarize(block):
            size, ix = block
            positions = left[ix,None] + np.arange(size)
            if relative_posture and width > 1:
                posture = _relative_posture(times[positions], static_units[positions],
                                          acc[positions]-static[positions], window_starts[ix], window_ends[ix])
                for name, column in posture.items():
                    feature[f"posture_{width}s__{name}"][ix] = column
            if raw_gait_acc is not None and width <= 3:
                raw = raw_magnitude[positions]
                feature[f"gait_{width}s__peak_jerk"][ix] = raw_jerk[positions[:, :-1]].max(axis=1)
                feature[f"gait_{width}s__dynamic_peak"][ix] = raw_dynamic[positions].max(axis=1)
                feature[f"gait_{width}s__sg_residual_rms"][ix] = np.sqrt(residual_energy[positions].mean(axis=1))
                feature[f"gait_{width}s__peak_excess"][ix] = raw.max(axis=1)-np.median(raw, axis=1)
            mag, dyn, j, turn = magnitude[positions], dynamic[positions], jerk[positions], turning[positions]
            q25, q50, q75, q95 = np.percentile(mag, [25,50,75,95], axis=1)
            means = np.mean(mag, axis=1)
            rms = np.sqrt(np.mean(dyn*dyn, axis=1))
            values["acc_magnitude_iqr"][ix] = q75-q25
            values["acc_burst_p95"][ix] = q95-q50
            values["acc_magnitude_range"][ix] = np.ptp(mag, axis=1)
            values["acc_magnitude_cv"][ix] = np.divide(np.std(mag, axis=1), means, out=np.full(len(ix), np.nan), where=means>1e-12)
            values["dynamic_rms"][ix] = rms
            values["dynamic_crest"][ix] = np.divide(np.max(dyn, axis=1), rms, out=np.full(len(ix), np.nan), where=rms>1e-12)
            values["jerk_rms"][ix] = np.sqrt(_window_nanmean(j*j))
            values["jerk_p95"][ix] = _window_p95(j)
            values["direction_turn_mean"][ix] = _window_nanmean(turn)
            values["direction_turn_p95"][ix] = _window_p95(turn)
            if width == 1:
                values["static_direction_dispersion"][ix] = 1-np.linalg.norm(_window_nanmean(static_units[positions]), axis=1)
                values["static_vector_rms"][ix] = np.sqrt(np.sum(np.var(static[positions], axis=1), axis=1))

        active_workers = min(workers, max(1, int(valid.sum()) // 512))
        for _ in bounded_map(summarize, _window_blocks(count, valid, active_workers), active_workers):
            if check_cancel:
                check_cancel()
        if width > 1:
            uleft = np.searchsorted(uniform_times, (wanted_left-times[0])/1e9, side="left")
            uright = np.searchsorted(uniform_times, (wanted_right-times[0])/1e9, side="left")
            ucount = uright-uleft
            spectral_valid = valid & (ucount >= round(.8*width*10))

            def spectrum(block):
                size, ix = block
                frequencies = np.fft.rfftfreq(int(size), .1)
                band = (frequencies >= .3) & (frequencies <= freq_max)
                if not band.any():
                    return
                if raw_gait_acc is not None and width == 3:
                    axes = uniform_axes[uleft[ix, None]+np.arange(size)]
                    peak, share = _gait_spectrum(axes, frequencies, band)
                    feature["gait_3s__dominant_frequency"][ix] = peak
                    feature["gait_3s__upper_band_share"][ix] = share
                x = uniform_dynamic[uleft[ix,None]+np.arange(size)]
                x = (x-np.mean(x, axis=1, keepdims=True))*np.hanning(int(size))
                power = np.abs(np.fft.rfft(x, axis=1))**2
                total = np.sum(power[:,1:], axis=1)
                peaks = np.argmax(power[:,band], axis=1)
                maximum = power[:,band][np.arange(len(ix)), peaks]
                nonzero = total > 1e-18
                values["periodicity_strength"][ix[nonzero]] = maximum[nonzero]/total[nonzero]
                values["dominant_frequency"][ix[nonzero]] = frequencies[band][peaks[nonzero]]

            active_workers = min(workers, max(1, int(spectral_valid.sum()) // 512))
            for _ in bounded_map(spectrum, _window_blocks(ucount, spectral_valid, active_workers), active_workers):
                if check_cancel:
                    check_cancel()
        feature.update({f"motion_{width}s__{key}": value for key,value in values.items()})
        metadata[f"motion_{width}s_fraction"] = coverage
        metadata[f"motion_{width}s_available"] = valid
        support_left = np.minimum(support_left, np.maximum(0,left-1))
        support_right = np.maximum(support_right, np.minimum(len(times)-1,right))
    return feature, metadata, support_left, support_right
