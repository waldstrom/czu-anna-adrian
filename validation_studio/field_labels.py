"""Optional field observations on the same wall clock as the logger."""
from __future__ import annotations

import csv
from io import StringIO

import numpy as np
import pandas as pd

MAX_BYTES = 8 * 1024**2
MAX_INTERVALS = 100_000
COLUMNS = ("animal_id", "start", "end", "label")


def read_intervals(data: bytes):
    """Strict, bounded UTF-8 table. Missing time is never filled between records."""
    if len(data) > MAX_BYTES:
        raise ValueError("Choose a label CSV up to 8 MiB.")
    try:
        text = data.decode("utf-8-sig")
        first = text.split("\n", 1)[0]
        delimiter = max(",;\t", key=first.count)
        reader = csv.reader(StringIO(text, newline=""), delimiter=delimiter, strict=True)
        header = [s.strip().lower() for s in next(reader, [])]
        if sorted(header) != sorted(COLUMNS):
            raise ValueError("Use exactly four columns in the label CSV: animal_id, start, end, label.")
        records = []
        for i, row in enumerate(reader, 2):
            if not row:
                continue
            if len(records) == MAX_INTERVALS:
                raise ValueError("Use at most 100,000 observed intervals.")
            if len(row) != 4 or any(not s.strip() or len(s) > 128 or not s.isprintable() for s in row):
                raise ValueError(f"Check row {i}. Supply four nonempty fields of up to 128 characters each.")
            records.append([s.strip() for s in row])
    except (UnicodeDecodeError, csv.Error) as exc:
        raise ValueError("Save labels as UTF-8 CSV with one interval per row.") from exc
    if not records:
        raise ValueError("Include at least one observed interval.")
    table = pd.DataFrame(records, columns=header)
    for col in ("start", "end"):
        valid = table[col].str.fullmatch(r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:\.\d{1,9})?")
        try:
            if not valid.all():
                raise ValueError()
            table[col] = pd.to_datetime(table[col], format="ISO8601").astype("datetime64[ns]").astype("int64")
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"Use YYYY-MM-DD HH:MM:SS[.fff] in {col}, in the logger's time zone.") from exc
    if (table.end <= table.start).any():
        raise ValueError("Every observed interval must end after it starts.")
    table.sort_values(["animal_id", "start"], inplace=True, ignore_index=True)
    same = table.animal_id.eq(table.animal_id.shift())
    if (same & (table.start < table.end.shift(fill_value=0))).any():
        raise ValueError("Observed intervals overlap for one animal. End one interval before starting another.")
    # Adjacent annotations of the same behaviour can jointly cover a window.
    joined = same & table.label.eq(table.label.shift()) & table.start.eq(table.end.shift(fill_value=0))
    return table.groupby((~joined).cumsum(), sort=False).agg(
        animal_id=("animal_id", "first"), start=("start", "first"),
        end=("end", "last"), label=("label", "first")).reset_index(drop=True)


class Intervals:
    def __init__(self, table):
        self.index = {animal: part for animal, part in table.groupby("animal_id", sort=False)}

    def for_windows(self, windows):
        """Select by assigned biological ID and exact time, without extrapolation."""
        pieces = []
        for (animal, session), group in windows.groupby(["animal_id", "session"], sort=False):
            source = self.index.get(animal)
            if source is None:
                continue
            left = source.end.searchsorted(pd.Timestamp(group.start.min()).value, side="right")
            right = source.start.searchsorted(pd.Timestamp(group.end.max()).value)
            part = source.iloc[left:right].rename(columns={"animal_id": "_animal", "start": "_time_ns",
                                                         "end": "_sample_end_ns"})
            pieces.append(part.assign(_session=session))
        rows = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame(
            columns=["_animal", "_time_ns", "_sample_end_ns", "_session", "label"])
        rows["_row_id"] = np.arange(len(rows))
        return rows

    def label_samples(self, frame):
        """Label training samples before assigning annotation identities."""
        labels = np.full(len(frame), "", dtype=object)
        times = frame.timestamp.to_numpy("datetime64[ns]").view("i8")
        for animal, indices in frame.groupby("animal_id", sort=False).indices.items():
            source = self.index.get(animal)
            if source is None:
                continue
            t = times[indices]
            pos = source.start.searchsorted(t, side="right") - 1
            inside = (pos >= 0) & (t < source.end.to_numpy()[pos])
            labels[indices[inside]] = source.label.to_numpy()[pos[inside]]
        frame["label"] = labels

    def complete_targets(self, windows):
        """Reject any training second interrupted between sensor samples."""
        keep = np.zeros(len(windows), dtype=bool)
        for animal, indices in windows.groupby("animal_id", sort=False).indices.items():
            source = self.index.get(animal)
            if source is None:
                continue
            group = windows.iloc[indices]
            pos = source.start.searchsorted(group.window_start_ns.to_numpy(), side="right") - 1
            keep[indices] = (pos >= 0) & (group.window_end_ns.to_numpy() <= source.end.to_numpy()[pos])
        return keep
