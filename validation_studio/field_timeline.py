"""Bounded recording overviews and original-row lookup on the logger clock.

Each part has its own index. Calendar pages need only minute summaries. Close
zooms read selected Parquet columns or just the raw clock and label mask
for parts that have not yet been prepared.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .runtime import digest, read_json

MS = 1_000_000
MINUTE = 60_000
MAX_BINS = 2400


def _samples(frame):
    ms = frame.timestamp.to_numpy("datetime64[ns]").view("i8") // MS
    movement = frame.vedba.to_numpy()
    ddmt = frame.vedba_ddmt.to_numpy() if "vedba_ddmt" in frame else np.zeros(len(ms))
    labelled = frame.label.ne("").to_numpy(dtype="i8")
    return ms, movement, ddmt, labelled


def index_part(directory, frame, times, edges, *, deferred=False):
    """Keep the original clock (before resampling) and lightweight display summaries."""
    path = directory / "clock.npy"
    np.save(path, times, allow_pickle=False)
    # Keep imported gaps and session boundaries even for very short cuts.
    # Two samples on opposite sides of a gap cannot establish a new cadence.
    splits = None
    if len(edges) > 2:
        breaks = directory / "breaks.npy"
        np.save(breaks, edges[1:-1], allow_pickle=False)
        splits = digest(breaks)
    if deferred:
        ms = times // MS
        labelled = frame.label.ne("").to_numpy(dtype="u1")
        if labelled.any():
            np.save(directory / "marked.npy", labelled, allow_pickle=False)
    else:
        ms, movement, ddmt, labelled = _samples(frame)
    minutes = ms // MINUTE
    indices = np.r_[0, np.flatnonzero(np.diff(minutes)) + 1]
    sizes = np.diff(np.r_[indices, len(ms)])
    columns = [minutes[indices] * MINUTE, sizes, np.add.reduceat(labelled, indices, dtype="i8")]
    if not deferred:
        columns.extend([np.add.reduceat(movement, indices), np.maximum.reduceat(movement, indices),
                        np.add.reduceat(ddmt, indices), np.maximum.reduceat(ddmt, indices)])
    summary = np.column_stack(columns)
    np.save(directory / "minutes.npy", summary, allow_pickle=False)
    # Monotone clocks admit binary search. For resets use disjoint ordered
    # runs, preserving input order even when two animals share wall time.
    return dict(clock_sha256=digest(path), clock_sorted=bool(np.all(np.diff(times) > 0)),
                clock_start=int(times.min() // MS), clock_end=int(times.max() // MS),
                clock_segments=len(edges) - 1, breaks_sha256=splits)


def coverage_rows(directory, info, first, last):
    """Read only a raw time and label mask for an unprepared selection."""
    def column(name):
        path = directory / name
        if not path.is_file() or path.is_symlink():
            raise ValueError("Missing recording index. Re-import the recording.")
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if array.shape != (info["source_rows"],):
            raise ValueError("Invalid recording index. Re-import the recording.")
        return array[first - 1:last]

    times = column("clock.npy") // MS
    labels = column("marked.npy") if info["labelled_rows"] else np.zeros(len(times), dtype="u1")
    return times, labels


def read_clock(directory, info):
    def verified(name):
        path = directory / (name + ".npy")
        if not path.is_file() or path.is_symlink() or digest(path) != info.get(name + "_sha256"):
            raise ValueError("The recording clock index has changed. Re-import the source.")
        return np.load(path, mmap_mode="r", allow_pickle=False)

    return verified("clock"), verified("breaks") if info["clock_segments"] > 1 else np.empty(0, dtype="i8")


def recording_bounds(folder, entries):
    """Return the logger extent of a manual row selection, including its last sample."""
    from .field_jobs import ID, MAX_BATCH_RANGES
    if not 1 <= len(entries) <= MAX_BATCH_RANGES:
        raise ValueError(f"Select 1–{MAX_BATCH_RANGES:,} recording ranges.")
    starts, stops = [], []
    for entry in entries:
        directory = folder / entry.source
        info = read_json(directory / "source.json") if ID.fullmatch(entry.source) else None
        if not info or not info.get("clock_sha256"):
            raise ValueError("Re-import this recording to build its time index.")
        first, last = entry.first, entry.last or info["source_rows"]
        if not 1 <= first <= last <= info["source_rows"]:
            raise ValueError("Invalid row selection. Check the first and last rows.")
        if first == 1 and last == info["source_rows"]:
            lo, hi = info["clock_start"], info["clock_end"]
        else:
            times = read_clock(directory, info)[0][first-1:last]
            lo, hi = int(times.min() // MS), int(times.max() // MS)
        starts.append(lo)
        stops.append(hi + int(np.ceil(1000 / (info.get("median_hz") or 10))))
    return {"start": min(starts), "stop": max(stops)}


def time_ranges(folder, entries, interval):
    """Intersect [start, stop) with the user's row choices before resource checks."""
    from .field_jobs import ID, MAX_RANGES
    left, right = interval["start"], interval["stop"]
    if right - left < 1000:
        raise ValueError("Select at least one complete second of recording time.")
    if not 1 <= len(entries) <= MAX_RANGES:
        raise ValueError(f"Select 1–{MAX_RANGES:,} recording ranges.")
    result, joined, isolated = [], set(), set()
    previous_edge = None
    for entry in entries:
        key = entry["source"]
        info = read_json(folder / key / "source.json") if ID.fullmatch(key) else None
        if not info or not info.get("clock_sha256"):
            raise ValueError("Re-import this recording to enable selection by time.")
        first, last = entry["first"] - 1, entry.get("last") or info["source_rows"]
        if not 0 <= first < last <= info["source_rows"]:
            raise ValueError("Invalid source rows for this time selection.")
        if info["clock_start"] >= right or info["clock_end"] < left:
            continue
        if (first == 0 and last == info["source_rows"] and
                left <= info["clock_start"] and info["clock_end"] < right):
            bounds = [(0, last - first)]
            breaks = None
        else:
            times, breaks = read_clock(folder / key, info)
            times = times[first:last]
            if info["clock_sorted"]:
                bounds = [times.searchsorted([left * MS, right * MS])]
            else:
                matches = (times >= left * MS) & (times < right * MS)
                bounds = np.flatnonzero(np.diff(np.r_[False, matches, False])).reshape(-1, 2)
        for begin, end in bounds:
            if begin == end:
                continue
            a, b = first + int(begin), first + int(end)
            # A single sample at a cut can complete the adjacent part's
            # window. The worker still checks clocks, IDs and sessions.
            group = info.get("group_id")
            if breaks is not None and breaks.searchsorted(b) - breaks.searchsorted(a + 1) == b - a - 1:
                if a != 0 and b != info["source_rows"]:
                    continue
                isolated.add(len(result))
            if group and a == 0 and previous_edge == (group, info["part_index"]):
                joined.update((len(result) - 1, len(result)))
            previous_edge = (group, info["part_index"] + 1) if group and b == info["source_rows"] else None
            result.append({**entry, "first": a + 1, "last": b})
            if len(result) > MAX_RANGES:
                raise ValueError("This interval crosses too many clock resets. Select fewer recordings.")
    result = [r for i, r in enumerate(result) if i not in isolated or i in joined]
    if not result:
        raise ValueError("No continuous samples in this interval. Check the selected dates and recording gaps.")
    return result


def recording_profile(folder, entries, start, stop, step, vedba_source, *, preview_signal=False):
    """Binned coverage with opt-in, bounded signal previews for indexed files."""
    from .field_jobs import ID, MAX_BATCH_RANGES
    length = (stop - start + step - 1) // step
    if not 1 <= length <= MAX_BINS or not 1 <= len(entries) <= MAX_BATCH_RANGES:
        raise ValueError("Choose a smaller overview or a coarser time scale.")
    counts, labelled, total, peaks = np.zeros((4, length))
    supplied = vedba_source == "ddmt"
    deferred = False
    if preview_signal:
        # Crop by the original logger clock before decoding any sensor values.
        # A time cap alone would be unbounded with many overlapping animals.
        if stop - start > 60 * MINUTE:
            raise ValueError("Zoom to one hour or less before previewing VeDBA.")
        requested = time_ranges(folder, [e.model_dump() for e in entries], {"start": start, "stop": stop})
        if sum(r["last"] - r["first"] + 1 for r in requested) > 200_000 or len(requested) > 64:
            raise ValueError("Zoom in or select fewer files to preview up to 200,000 samples in 64 ranges.")
    else:
        requested = (e.model_dump() for e in entries)
    for item in requested:
        source = item["source"]
        if not ID.fullmatch(source):
            raise ValueError("Invalid recording reference.")
        directory = folder / source
        info = read_json(directory / "source.json")
        if not info or not info.get("clock_sha256"):
            raise ValueError("Re-import this recording to build its time index.")
        first, last = item["first"], item["last"] or info["source_rows"]
        if not 1 <= first <= last <= info["source_rows"]:
            raise ValueError("Invalid preview row selection.")
        deferred |= bool(info.get("deferred")) and not preview_signal
        if info["clock_start"] >= stop or info["clock_end"] < start:
            continue
        if info.get("deferred") and not preview_signal:
            if first == 1 and last == info["source_rows"] and not (start % MINUTE or step % MINUTE or stop % MINUTE):
                t, n, marked = np.load(directory / "minutes.npy", mmap_mode="r", allow_pickle=False).T
            else:
                t, marked = coverage_rows(directory, info, first, last)
                n = None
            mask = (t >= start) & (t < stop)
            ix = (t[mask] - start) // step
            counts += np.bincount(ix, weights=n[mask] if n is not None else None, minlength=length)
            labelled += np.bincount(ix, weights=marked[mask], minlength=length)
            continue
        if supplied and not info.get("ddmt_available"):
            raise ValueError("This recording does not have a usable VeDBA column.")
        if info.get("deferred") or first != 1 or last != info["source_rows"]:
            # Match the same raw-row and resampling policy as a partial job.
            from .field_jobs import frames
            subset = [{**item, "last": last, "input": info}]
            frame = next(frames(folder, subset, lambda _: None, inference=True))
        elif not (start % MINUTE or step % MINUTE or stop % MINUTE):
            minute = np.load(directory / "minutes.npy", mmap_mode="r", allow_pickle=False)
            ms, n, marked, calc, peak, original, high = minute.T
            t = ms.astype("i8")
            mask = (t >= start) & (t < stop)
            ix = (t[mask] - start) // step
            np.add.at(counts, ix, n[mask])
            np.add.at(labelled, ix, marked[mask])
            np.add.at(total, ix, (original if supplied else calc)[mask])
            np.maximum.at(peaks, ix, (high if supplied else peak)[mask])
            continue
        else:
            columns = ["timestamp", "label", "vedba"] + (["vedba_ddmt"] if supplied else [])
            frame = pd.read_parquet(directory / "samples.parquet", columns=columns,
                                    filters=[("timestamp", ">=", pd.Timestamp(start, unit="ms")),
                                             ("timestamp", "<", pd.Timestamp(stop, unit="ms"))])
        if supplied and "vedba_ddmt" not in frame:
            raise ValueError("Missing or invalid DDMT VeDBA in this interval. Inspect the source or recalculate VeDBA.")
        ms, calc, original, marked = _samples(frame)
        mask = (ms >= start) & (ms < stop)
        ix = (ms[mask] - start) // step
        signal = (original if supplied else calc)[mask]
        counts += np.bincount(ix, minlength=length)
        labelled += np.bincount(ix, weights=marked[mask], minlength=length)
        total += np.bincount(ix, weights=signal, minlength=length)
        np.maximum.at(peaks, ix, signal)
    bins = [[int(i), int(counts[i]), None if deferred else round(total[i] / counts[i], 7),
             None if deferred else round(peaks[i], 7),
             int(labelled[i])] for i in np.flatnonzero(counts)]
    return dict(bins=bins, samples=int(counts.sum()), labelled=int(labelled.sum()),
                **({"deferred": True, "coverage_only": True} if deferred else {}),
                start=start, stop=stop, step=step, vedba_source=vedba_source)
