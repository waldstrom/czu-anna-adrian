"""Match annotations to finished predictions without affecting model inputs."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import target_mask


def _labels(values, classes=()):
    """Normalise once per name, retaining unfamiliar names for the audit."""
    codes, names = pd.factorize(values, use_na_sentinel=False)
    names = pd.Series(names, dtype="string").fillna("").str.strip()
    names = names.where(target_mask(names, {"unlabelled_policy": "context_only"}), "")
    if classes:
        # Respect exact spellings when a local model distinguishes e.g. A/a.
        aliases = {}
        for label in classes:
            key = label.casefold()
            aliases[key] = label if key not in aliases else None
        names = names.map(lambda s: s if s in classes else aliases.get(s.casefold()) or s)
    return names.to_numpy(dtype=object)[codes]


def _cover(left, right, labels, starts, ends, mixed=None):
    """Find all source intervals [left, right) touching each [start, end).

    Source intervals are sorted and disjoint. Prefix counts capture even
    a one-sample gap or a change that returns to the initial label.
    """
    first = left.searchsorted(starts, side="right") - 1
    last = left.searchsorted(ends, side="left") - 1
    gaps = first < 0
    first = first.clip(min=0)
    last = last.clip(min=0)
    gaps |= right[last] < ends
    breaks = np.r_[0, np.cumsum(right[:-1] != left[1:])]
    gaps |= breaks[last] != breaks[first]

    changes = np.r_[0, np.cumsum(labels[1:] != labels[:-1])]
    transitions = changes[last] != changes[first]
    missing = labels == ""
    if mixed is not None:
        # A resampled cell can already contain a labelled transition.
        missing &= ~mixed
        counts = np.r_[0, np.cumsum(mixed)]
        transitions |= counts[last + 1] != counts[first]
    counts = np.r_[0, np.cumsum(missing)]
    gaps |= counts[last + 1] != counts[first]
    return np.where(gaps | transitions, "", labels[first]), transitions & ~gaps


def resample_labels(source, labels, grid, step):
    """Keep a grid cell only when all overlapping source labels agree."""
    right = np.r_[source[1:], grid[-1] + step]
    return _cover(source, right, _labels(labels), grid, grid + step)


def attach_observations(predicted: pd.DataFrame, rows: pd.DataFrame, frame: pd.DataFrame,
                        classes: list[str], *, paper: bool = False) -> pd.DataFrame:
    """Return every prediction with its independent annotation and coverage.

    Each row points to a label at frame.iloc[_row_id]. Its interval is
    half-open in nanoseconds. Missing time, partial labels and changes of
    behaviour are excluded from scoring. 'matched' means comparable, even
    when the model guessed the wrong class.
    """
    if predicted.empty or rows.empty or "label" not in frame:
        return predicted.assign(observed="", observation_status="gap")
    pool = paper and "Fast locomotion" in classes
    names = [*classes, "Running", "Trotting"] if pool else classes
    labels = _labels(frame["label"], names)
    mixed = frame["label_mixed"].eq(True).to_numpy(dtype=bool) if "label_mixed" in frame else None
    positions = rows["_row_id"].to_numpy(dtype=np.int64)
    left = rows["_time_ns"].to_numpy(dtype=np.int64)
    right = rows["_sample_end_ns"].to_numpy(dtype=np.int64)
    starts = predicted["start"].to_numpy(dtype="datetime64[ns]").view("int64")
    ends = predicted["end"].to_numpy(dtype="datetime64[ns]").view("int64")
    windows = predicted.groupby(["animal_id", "session"], sort=False).indices
    observed = np.full(len(predicted), "", dtype=object)
    transitions = np.zeros(len(predicted), dtype=bool)
    for key, source in rows.groupby(["_animal", "_session"], sort=False).indices.items():
        source = source[np.argsort(left[source], kind="stable")]
        a, b = left[source], right[source]
        if (b <= a).any() or (b[:-1] > a[1:]).any():
            raise ValueError(f"Overlapping or empty label intervals for {key[0]} in session {key[1]}. "
                             "Check start and end times.")
        if key not in windows:
            continue
        target, index = windows[key], positions[source]
        observed[target], transitions[target] = _cover(
            a, b, labels[index], starts[target], ends[target], None if mixed is None else mixed[index])
    if pool:
        # The study drops transitions before combining the two behaviours.
        observed[np.isin(observed, ["Running", "Trotting"])] = "Fast locomotion"
    status = np.where(np.isin(observed, classes), "matched", "unknown")
    status[observed == ""] = "gap"
    status[transitions] = "mixed"
    return predicted.assign(observed=observed, observation_status=status)
