"""Clock-first imports for inference. Sensor preparation happens in the worker."""
from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd
import psutil

from . import recordings as rec
from .field_timeline import index_part
from .runtime import digest, now, write_json

CLOCK_KEYS = {"date", "time", "timestamp", "animal_id", "session"}
INDEX_FIELDS = CLOCK_KEYS | {"bookmark", "event", "label"}


def _clock_rows(path, start, stop, paper, source_offset, notes):
    """Project just the clock, identity and annotation fields with the CSV C parser."""
    encoding, sep, header, col = rec._text_layout(path)
    fields = rec._mapping(header)
    selected = {i: key for key, i in fields.items() if key in INDEX_FIELDS}
    # For plain XYZ the first column provides the row count only, with no
    # numeric conversion. The inferred clock uses absolute source positions.
    positions = sorted(selected) or [0]
    limit = min(rec.MAX_ROWS, int(psutil.virtual_memory().available * .6 / 1400))
    if stop is not None and stop - start > limit:
        raise rec.PartLimitError("Select a smaller recording part.", limit)
    margin = 1000 if {"timestamp", "date", "time"} & fields.keys() else 0
    left = min(start, margin)
    count = limit + 1 if stop is None else stop - start
    try:
        data = pd.read_csv(path, sep=sep, encoding=encoding, header=None, index_col=False,
                           skiprows=start - left + int(not col), usecols=positions, dtype=str,
                           nrows=left + count + (margin if stop is not None else 0),
                           na_filter=False, skip_blank_lines=False)
    except pd.errors.EmptyDataError as exc:
        raise ValueError("No measurements in this row range.") from exc
    if len(data) <= left or (stop is not None and len(data) < left + count):
        raise ValueError("Check the first and last data rows of the recording.")
    if stop is None and len(data) > limit:
        raise rec.PartLimitError("Select a smaller recording part.", limit)
    data.rename(columns=selected, inplace=True)
    for name in selected.values():
        data[name] = data[name].str.strip()
    end = min(len(data), left + count)
    frame = data.iloc[left:end].reset_index(drop=True)
    if margin:
        keys = [name for name in selected.values() if name in CLOCK_KEYS]
        # Preserve the fractional positions of both edge seconds, even if
        # a crowded DDMT bookmark crosses a manually or automatically cut part.
        def neighbours(i, direction):
            marks = []
            while 0 <= i + direction < len(data):
                if any(data[key].iat[i] != data[key].iat[i + direction] for key in keys):
                    break
                i += direction
                marks.append(data["bookmark"].iat[i] if "bookmark" in fields else "")
            return marks
        prior = neighbours(left, -1)[::-1]
        following = neighbours(end - 1, 1)
        frame.attrs["edge_counts"] = len(prior), len(following)
        if "bookmark" in fields:
            frame.attrs["edge_bookmarks"] = prior, following

    rec._text_annotations(frame, header, fields, paper, notes, source_offset, start)
    # Use the shared mapping precedence, including the chosen label column.
    # Axis availability here describes the header, not a sensor quality check.
    projection = frame.head(0).copy()
    for channel in rec.MAG:
        if channel in fields:
            projection[channel] = 0.
    if "vedba" in fields:
        projection["vedba_ddmt"] = 0.
    mapping = rec.header_mapping(header, paper_codes=paper, col=col, frame=projection)
    mapping["has_mag"] = "mag_x" in fields
    return frame, mapping


def prepare_stream(path, name, directory, rate, paper, start, stop, thumb, *, source_offset=0):
    """Stage an indexed upload without interpolation, feature or table generation."""
    path, directory = Path(path), Path(directory)
    with path.open("rb") as stream:
        prefix = stream.read(1024)
    if path.suffix.lower() in {".bin", ".raw", ".ddmt"} or b"\0" in prefix or prefix[1006:1009] == b"SPA":
        from .field_api import prepare
        return prepare(path, name, directory, rate, paper, start, stop, thumb, source_offset=source_offset)
    if start < 0 or (stop is not None and stop <= start):
        raise ValueError("Select a valid source row range.")
    if rate is not None and not 1 <= rate <= 1000:
        raise ValueError("Source sampling rate must be 1–1000 Hz, or blank for automatic timing.")
    notes = ["Clock indexed. Sensor channels and supplied VeDBA will be checked during inference."]
    try:
        frame, mapping = _clock_rows(path, start, stop, paper, source_offset, notes)
    except (UnicodeError, csv.Error, pd.errors.ParserError) as exc:
        raise ValueError("Cannot read recording rows. Check text encoding, quoting and delimiters.") from exc
    needs_id = "animal_id" not in frame
    if needs_id:
        frame["animal_id"] = name.rsplit(".", 1)[0]
    if "session" not in frame:
        frame["session"] = path.stem
    if "label" not in frame:
        frame["label"] = ""
    if frame.animal_id.eq("").any() or frame.session.eq("").any():
        raise ValueError("Blank animal or recording identifiers. Fill them in before importing.")
    first = source_offset + start
    times, edges, hz, median = rec._clock(frame, rate, first, notes)
    _, convert, counts = rec._grid_shape(times, edges)
    clock = index_part(directory, frame, times, edges, deferred=True)
    info = dict(**mapping, **clock, deferred=True, name=name, id=directory.name,
                sha256=digest(path), source_start=start, source_stop=stop,
                example=False, declared_rate=rate, study_codes=paper, thumb=thumb, created=now(),
                source_rows=len(frame), rows=int(counts.sum()), animals=frame.animal_id.unique().tolist(),
                needs_id=needs_id, sessions=len(edges) - 1, start=pd.Timestamp(times.min()).isoformat(),
                end=pd.Timestamp(times.max()).isoformat(), rate_hz=round(hz, 6),
                median_hz=round(median, 6), target_hz=10, resampled=bool(convert.any()),
                sampling="native" if not convert.any() else "resampled" if convert.all() else "mixed",
                resampled_sessions=int(convert.sum()), forced_grid=False,
                labelled_rows=int(frame.label.ne("").sum()), event_used=frame.attrs.get("event_used"),
                paper_codes=paper, start_row=first, stop_row=first + len(frame),
                raw_start=pd.Timestamp(times[0]).isoformat(), raw_end=pd.Timestamp(times[-1]).isoformat(),
                warnings=notes)
    if "clock_audit" in frame.attrs:
        info["clock_audit"] = frame.attrs["clock_audit"]
    write_json(directory / "source.json", info)
    return info
