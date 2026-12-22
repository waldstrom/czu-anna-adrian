"""Sparse day and file summaries for the pre-inference calendar."""
from __future__ import annotations

from collections import defaultdict
from math import ceil

import numpy as np

from .field_jobs import ID, MAX_BATCH_RANGES, frames
from .field_timeline import MS, _samples, coverage_rows
from .runtime import read_json

DAY = 86_400_000  # Logger milliseconds. No browser time zone or DST correction.
SIGNAL_FIELDS = ("sum_vedba", "peak_vedba", "sum_ddmt", "peak_ddmt")


def _index(directory, name):
    path = directory / name
    if path.is_symlink() or not path.is_file():
        raise ValueError("Missing recording index. Re-import the recording.")
    return np.load(path, mmap_mode="r", allow_pickle=False)


def _spans(directory, info, first, last):
    """Get selected [start, stop) spans without scanning the whole sample clock."""
    period = ceil(1000 / (info.get("median_hz") or 10))

    def end(at):
        # Estimating the final sample's width must not create observations
        # on the following day when a later session also starts that day.
        return min(at + period, (at // DAY + 1) * DAY)

    if first == 1 and last == info["source_rows"] and info["clock_segments"] == 1:
        yield info["clock_start"], end(info["clock_end"])
        return
    # Preview only. Touch two clock entries per continuous section. Inference
    # separately verifies index checksums before resolving the selected rows.
    times = _index(directory, "clock.npy")
    if times.shape != (info["source_rows"],):
        raise ValueError("Invalid recording clock. Re-import the recording.")
    start = first - 1
    if info["clock_segments"] > 1:
        breaks = _index(directory, "breaks.npy")
        if (breaks.shape != (info["clock_segments"] - 1,) or breaks.dtype.kind != "i"
                or breaks[0] <= 0 or breaks[-1] >= len(times) or np.any(np.diff(breaks) <= 0)):
            raise ValueError("Invalid session boundaries. Re-import the recording.")
        for stop in breaks[(breaks > start) & (breaks < last)]:
            yield int(times[start] // MS), end(int(times[stop - 1] // MS))
            start = stop
    yield int(times[start] // MS), end(int(times[last - 1] // MS))


def _union(spans):
    """Collapse touching parts and overlapping sessions for file selection only."""
    merged = []
    for start, stop in sorted(spans):
        if merged and merged[-1][1] >= start:
            merged[-1][1] = max(merged[-1][1], stop)
        else:
            merged.append([start, stop])
    return merged


def _summary():
    return dict(samples=0, labelled=0, sum_vedba=0., peak_vedba=0., sum_ddmt=0., peak_ddmt=0.)


def _totals(folder, entry, info, last):
    deferred = info.get("deferred")
    if entry.first == 1 and last == info["source_rows"]:
        minute = _index(folder / entry.source, "minutes.npy")
        if deferred:
            t, n, labelled = minute.T
        else:
            t, n, labelled, calc, peak, ddmt, high = minute.T
    elif deferred:
        t, labelled = coverage_rows(folder / entry.source, info, entry.first, last)
        n = None
    else:
        # A manual row cut can change the resampling grid and edge filters.
        # Reuse the same partial preparation as the finer timeline views.
        selected = [{**entry.model_dump(), "last": last, "input": info}]
        data = next(frames(folder, selected, lambda _: None, inference=True))
        t, calc, ddmt, labelled = _samples(data)
        n, peak, high = None, calc, ddmt

    # A reset or another animal can revisit the same date later in the file.
    days = t.astype("i8", copy=False) // DAY * DAY
    edges = np.r_[0, np.flatnonzero(np.diff(days)) + 1, len(days)]
    totals = defaultdict(_summary)
    for a, b in zip(edges, edges[1:]):
        row = totals[int(days[a])]
        row["samples"] += int(n[a:b].sum() if n is not None else b - a)
        row["labelled"] += int(labelled[a:b].sum())
        if deferred:
            continue
        row["sum_vedba"] += float(calc[a:b].sum())
        row["peak_vedba"] = max(row["peak_vedba"], float(peak[a:b].max()))
        row["sum_ddmt"] += float(ddmt[a:b].sum())
        row["peak_ddmt"] = max(row["peak_ddmt"], float(high[a:b].max()))
    return totals


def _combine(dest, item):
    dest["start"] = min(dest.get("start", item["start"]), item["start"])
    dest["stop"] = max(dest.get("stop", item["stop"]), item["stop"])
    for key in ("samples", "labelled", "sum_vedba", "sum_ddmt", "seconds"):
        dest[key] = dest.get(key, 0) + item[key]
    for key in ("peak_vedba", "peak_ddmt"):
        dest[key] = max(dest.get(key, 0.), item[key])


def recording_calendar(folder, entries):
    """Summarise selected ranges per occupied date and original recording.

    Signal statistics count prepared samples. Deferred sources show raw sample
    and label coverage. Seconds estimate the duration of each individual session
    using the median interval for its final sample.
    """
    if not 1 <= len(entries) <= MAX_BATCH_RANGES:
        raise ValueError(f"Select 1–{MAX_BATCH_RANGES:,} recording ranges.")
    files = defaultdict(dict)
    deferred = False
    for entry in entries:
        if not ID.fullmatch(entry.source):
            raise ValueError("Invalid recording reference.")
        directory = folder / entry.source
        info = read_json(directory / "source.json")
        if not info or not info.get("clock_sha256"):
            raise ValueError("Re-import this recording to build its time index.")
        deferred |= bool(info.get("deferred"))
        last = entry.last or info["source_rows"]
        if not 1 <= entry.first <= last <= info["source_rows"]:
            raise ValueError("Check the first and last rows of the recording.")

        key = info.get("group_id") or entry.source
        totals = _totals(folder, entry, info, last)
        for start, stop in _spans(directory, info, entry.first, last):
            for day in range(start // DAY * DAY, stop, DAY):
                if day not in totals:
                    continue
                lo, hi = max(start, day), min(stop, day + DAY)
                row = totals[day]
                row["start"] = min(row.get("start", lo), lo)
                row["stop"] = max(row.get("stop", hi), hi)
                row["seconds"] = row.get("seconds", 0.) + (hi - lo) / 1000
                row.setdefault("spans", []).append((lo, hi))
        for day, row in totals.items():
            if "start" not in row:
                raise ValueError("Recording clock and calendar disagree. Re-import the recording.")
            item = files[day].setdefault(key, {"id": key, "spans": []})
            if info.get("deferred"):
                item["deferred"] = True
            item["spans"].extend(row["spans"])
            _combine(item, row)

    days = []
    for day in sorted(files):
        row = dict(day=day, files=list(files[day].values()))
        for item in row["files"]:
            spans = _union(item.pop("spans"))
            if len(spans) > 1:
                item["spans"] = spans
            _combine(row, item)
            if item.get("deferred"):
                row["deferred"] = True
                for key in SIGNAL_FIELDS:
                    item[key] = None
        if row.get("deferred"):
            for key in SIGNAL_FIELDS:
                row[key] = None
        days.append(row)
    if not days:
        raise ValueError("No samples in the selected ranges.")
    return dict(start=days[0]["start"], stop=days[-1]["stop"], days=days,
                **({"deferred": True, "coverage_only": True} if deferred else {}))
