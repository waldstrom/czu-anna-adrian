"""Reuse deterministic, complete-animal features inside one validation call.

The engine retains the canonical frame from _prepare unchanged. Only exact,
ordered copies of its whole-animal slices qualify. Fitted preprocessing,
column selection, class weights and estimators never enter this cache.
"""
from collections import Counter
from copy import deepcopy

import numpy as np
import pandas as pd

from .features import FeatureBatch
from .multitemporal_features import context_diagnostics


def _combine(batches, config):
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


def partition_extractor(frame, config, extract):
    """Return a lazy extractor scoped to this frame and this frozen design."""
    if (config.get("timestamp_policy") != "exact_elapsed" or
            config.get("unlabelled_policy") != "context_only" or
            config["validation"]["strategy"] != "leave_one_animal_out" or
            config["training"]["rare_phase_augmentation"] or frame.empty or
            not frame["_row_id"].is_unique or not frame["_segment"].is_monotonic_increasing):
        return extract
    animals = frame["_animal"].to_numpy()
    cuts = np.r_[0, np.flatnonzero(animals[1:] != animals[:-1])+1, len(frame)]
    segments = frame["_segment"].to_numpy()
    blocks = {}
    for start, stop in zip(cuts[:-1], cuts[1:]):
        if animals[start] in blocks or (start and segments[start-1] == segments[start]):
            return extract
        blocks[animals[start]] = (start, frame.iloc[start:stop])
    frozen = deepcopy(config)
    cache = {}

    def build(rows, settings, check_cancel=None, *, training=False):
        if settings != frozen or rows.empty or "_animal" not in rows:
            return extract(rows, settings, check_cancel, training=training)
        selected = []
        cursor, previous = 0, -1
        while cursor < len(rows):
            if check_cancel:
                check_cancel()
            animal = rows["_animal"].iat[cursor]
            start, canonical = blocks.get(animal, (-1, None))
            # Exact frame equality includes source row IDs, original index,
            # ordering, segment/ordinal, clocks, labels, bouts and sensors.
            if start <= previous or not canonical.equals(rows.iloc[cursor:cursor+len(canonical)]):
                return extract(rows, settings, check_cancel, training=training)
            selected.append(animal)
            previous, cursor = start, cursor+len(canonical)
        for animal in selected:
            if animal not in cache:
                cache[animal] = extract(blocks[animal][1], settings, check_cancel, training=training)
        return _combine([cache[animal] for animal in selected], settings)

    return build
