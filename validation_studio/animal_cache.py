"""Reuse deterministic, complete-animal features inside one validation call.

The engine retains the canonical frame from _prepare unchanged. Only exact,
ordered copies of its whole-animal slices qualify. Fitted preprocessing,
column selection, class weights and estimators never enter this cache.
"""
from copy import deepcopy

import numpy as np

from .features import combine_batches


def partition_extractor(frame, config, extract, *, progress=None, complete_animal=None):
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
        if progress:
            reused = [animal for animal in selected if animal in cache]
            if reused:
                count = sum(len(cache[animal].X) for animal in reused)
                progress({"stage": "feature_reuse", "windows": count,
                    "message": f"Reusing {count:,} feature windows for {', '.join(map(str, reused))} in this partition."})
        for animal in selected:
            if animal not in cache:
                if progress and complete_animal is None:
                    count = len(blocks[animal][1])
                    progress({"stage": "feature_animal", "animal": str(animal), "rows": count,
                        "message": f"Extracting features for {animal} from {count:,} sensor rows."})
                # The optional persistent extractor may see only complete,
                # equality-checked animals. Every fallback above uses extract.
                build_animal = extract if complete_animal is None else complete_animal
                cache[animal] = build_animal(blocks[animal][1], settings, check_cancel, training=training)
        return combine_batches([cache[animal] for animal in selected], settings)

    return build
