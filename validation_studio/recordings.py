"""Bounded, offline recording import for the 10 Hz models in the browser app.

The publication pipeline keeps its own native-time import. Here each contiguous
run has its own clock, interpolation, anti-alias filtering and display VeDBA.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import re
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
from scipy.signal import butter, savgol_filter, sosfiltfilt

from .revision_data import BEHAVIORS, IDENTITY

MAX_FILE_BYTES = 128 * 1024**2
MAX_ROWS = 1_000_000
MAX_SESSIONS = 10_000
TARGET_NS = 100_000_000
ACC = ["acc_x", "acc_y", "acc_z"]
MAG = ["mag_x", "mag_y", "mag_z"]
BINARY_HELP = ("Unrecognized Wildbyte binary. Export raw acceleration, optional magnetometer, "
               "date and millisecond time as text in DDMT, or use an unmerged RS .raw export.")
SPLIT_HELP = "Choose a smaller row range in Import recordings."


class PartLimitError(ValueError):
    """The local importer may retry a smaller portion of this recording."""

    def __init__(self, message, max_rows=None):
        super().__init__(message)
        self.max_rows = max_rows


def _key(name):
    return re.sub("[^a-z0-9]", "", name.lower())


def _mapping(header):
    """Match original axes only. Smoothed channels are different measurements."""
    aliases = {
        "animal_id": ("animalid", "animal", "individualid", "individual", "id"),
        "session": ("recordingid", "session", "sessionid", "deployment", "deploymentid", "filename"),
        "timestamp": ("timestamp", "datetime", "datetimeutc", "isotime", "datetimeiso8601"),
        "date": ("date", "dateddmmyyyy"),
        "time": ("timehhmmssddd", "timehhmmsssss", "timehhmmss", "time"),
        "label": ("category", "label", "behaviour", "behavior", "behaviourlabel", "behaviorlabel"),
        "bookmark": ("bookmarknumber", "bookmarkid", "bookmarkno", "bookmark"),
        "event": ("markedevent", "markedeventcode"),
        "vedba": ("vedba", "vedbag"),
    }
    for axis in "xyz":
        aliases["acc_" + axis] = (f"acc{axis}", f"acc{axis}g", f"acceleration{axis}",
                                 f"acceleration{axis}g", f"accelerometer{axis}", f"a{axis}", axis)
        aliases["mag_" + axis] = (f"mag{axis}", f"mag{axis}gauss", f"magnetometer{axis}", f"m{axis}")
    keys = [_key(name) for name in header]
    fields = {}
    for field, options in aliases.items():
        for key in options:
            if key in keys:
                if keys.count(key) != 1:
                    raise ValueError(f"Duplicate columns for {field}. Keep one channel.")
                fields[field] = keys.index(key)
                break
    if not set(ACC) <= fields.keys():
        raise ValueError("Include the three original acceleration columns Acc_x, Acc_y, Acc_z in g.")
    if set(MAG) & fields.keys() and not set(MAG) <= fields.keys():
        raise ValueError("Include all three magnetometer axes Mag_x, Mag_y, Mag_z or remove all three.")
    return fields


def _text_layout(path):
    with path.open("rb") as source:
        first = source.readline(65537)
    if not first or len(first) > 65536:
        raise ValueError("Expected a non-empty file and a header under 64 KiB.")
    try:
        line, encoding = first.decode("utf-8-sig"), "utf-8-sig"
    except UnicodeDecodeError:
        line, encoding = first.decode("cp1252"), "cp1252"
    sep = "\t" if "\t" in line else ";" if ";" in line else ","
    header = next(csv.reader([line], delimiter=sep, strict=True))
    while header and not header[-1].strip():
        header.pop()
    if len(header) > 128:
        raise ValueError("More than 128 columns. Export only sensor, time, ID and label columns.")
    # DDMT COL files are headerless tab-separated acceleration in XYZ order.
    col = (sep == "\t" and len(header) == 3 and
           all(re.fullmatch(r"[-+0-9.,eE]+", s.strip()) for s in header))
    return encoding, sep, ACC if col else header, col


def _mapped(target, source, index=None, note=""):
    unit = ("g" if target in ACC or target.startswith("vedba") else
            "gauss" if target in MAG else "")
    return dict(target=target, source=source, index=index, unit=unit, note=note)


def _derived_columns(mapping, *, filename_id=False):
    """Document fallback channels as well as the actual source columns."""
    targets = {item["target"] for item in mapping}
    if "timestamp" not in targets:
        mapping.append(_mapped("timestamp", "Source Hz", note="Synthetic clock starting at 1970-01-01."))
    if "animal_id" not in targets:
        if filename_id:
            session = next(item for item in mapping if item["target"] == "session")
            mapping.append(_mapped("animal_id", session["source"], session["index"],
                                   "Extract DT ID from study filenames, e.g. 032_DT1 → DT1."))
        else:
            mapping.append(_mapped("animal_id", "File name", note="Provisional ID, check the range assignment."))
    if "session" not in targets:
        mapping.append(_mapped("session", "File name", note="Split at gaps, clock resets and animal changes."))
    mapping.append(_mapped("vedba", "Acc X, Y, Z", note="Default. Five-sample quadratic SG, "
                           "centred 2 s static mean, then norm of dynamic acceleration."))


def header_mapping(header, *, paper_codes=False, col=False, frame=None):
    """Describe the parser's actual aliases and precedence. Display positions start at one."""
    fields = _mapping(header)
    mapping, ignored = [], []
    event_used = frame.attrs.get("event_used") if frame is not None else None
    names = {i: name for name, i in fields.items()}
    for i, source in enumerate(header):
        name = names.get(i)
        reason = None
        if name is None:
            reason = ("Smoothed channel excluded." if _key(source).endswith(("sm", "smoothed"))
                      else "No matching field or a higher-priority alias was selected.")
        elif name in MAG and frame is not None and name not in frame:
            reason = "Magnetic axes were empty or all zero."
        elif name in {"date", "time"} and "timestamp" in fields:
            reason = "Full timestamp takes precedence."
        elif name == "event" and event_used is False:
            reason = "Text labels take precedence."
        elif name == "label" and event_used:
            reason = "Empty text labels replaced by event codes."
        elif name == "vedba" and frame is not None and "vedba_ddmt" not in frame:
            reason = "VeDBA must be finite and non-negative throughout the selected data."
        if reason:
            ignored.append(dict(source=source, index=i + 1, note=reason))
            continue
        target, note = name, ""
        if name in ACC + MAG:
            note = "Headerless XYZ order." if col else "Original axis. Check input units, no scaling applied."
        elif name == "event":
            target = "label"
            note = ("Study codes 1–6 and 8. Codes 0 and 7 are unlabelled." if paper_codes
                    else "Nonzero event codes kept as labels.")
            if event_used is None and "label" in fields:
                note = "Only if the text label column is empty. " + note
        elif name == "label":
            note = "Reference annotations only during inference."
        elif name == "bookmark":
            note = ("Clock reconstruction only. Separate distinct bookmark blocks in crowded "
                    "whole seconds. Ordinary bookmark changes keep the same session.")
        elif name == "vedba":
            target, note = "vedba_ddmt", "Optional supplied VeDBA. Uses the same time grid as the axes."
        elif name in {"date", "time"}:
            target, note = "timestamp", "Combine day-first date and time."
        elif name == "timestamp":
            note = "Explicit offsets converted to UTC. Other times retain the logger clock."
        elif name == "session":
            note = "Split at gaps, clock resets and animal changes."
        mapping.append(_mapped(target, f"Column {i + 1}" if col else source, i + 1, note))
    filename = "session" in fields and _key(header[fields["session"]]) == "filename"
    _derived_columns(mapping, filename_id=filename and (frame is None or "animal_id" in frame))
    return dict(format="DDMT COL" if col else "delimited text", column_mapping=mapping,
                ignored_columns=ignored, supplied_vedba="vedba" in fields,
                ddmt_available=None if frame is None and "vedba" in fields else
                frame is not None and "vedba_ddmt" in frame)


def _binary_mapping(kind, has_mag=True):
    mapping, ignored = [], []
    spa = kind == "Wildbyte Daily Diary Thumb SPA"
    rs = kind == "DDMT RAW RS"
    for i, name in enumerate(ACC + MAG):
        if spa:
            source = ("ACC" if i < 3 else "MAG") + " word " + "YXZYXZ"[i]
            note = ("−scale", "−scale", "+scale", "÷ −2200", "÷ 2200", "÷ 2200")[i]
            note += " (Thumb calibration, truncated to 1/4096)."
        else:
            source = ("RS int32 channel " if rs else "Float32 channel ") + str(i + 1)
            note = "Fixed point ÷ 4096." if rs else "Read as stored. May already be processed."
        if name in MAG and not has_mag:
            ignored.append(dict(source=source, index=None, note="All magnetic axes were zero."))
        else:
            mapping.append(_mapped(name, source, note=note))
    if spa or rs:
        mapping.append(_mapped("timestamp", "Sector calendar + sample second" if spa else "RS calendar fields",
                               note="Logger clock, whole-second fractions reconstructed when needed."))
    if not spa:
        ignored.append(dict(source="Channels 7–10", index=None, note="Outside the six-axis input profile."))
    _derived_columns(mapping)
    return dict(format=kind, column_mapping=mapping, ignored_columns=ignored,
                supplied_vedba=False, ddmt_available=False)


def preview_mapping(path, *, paper_codes=False, thumb=False):
    """Inspect only the header. The complete import still checks samples and binary layout."""
    path = Path(path)
    with path.open("rb") as stream:
        prefix = stream.read(1024)
    if prefix[1006:1009] == b"SPA":
        return {**_binary_mapping("Wildbyte Daily Diary Thumb SPA"), "needs_thumb": not thumb}
    if prefix[:2] == b"RS" and (path.suffix.lower() == ".raw" or b"\0" in prefix):
        return _binary_mapping("DDMT RAW RS")
    if prefix[4:8] == b"\x0a\0\0\0":
        return _binary_mapping("DDMT accel binary")
    if path.suffix.lower() in {".bin", ".raw", ".ddmt"} or b"\0" in prefix:
        raise ValueError(BINARY_HELP)
    try:
        encoding, sep, header, col = _text_layout(path)
    except (UnicodeError, csv.Error) as exc:
        raise ValueError("Cannot read the recording header. Check its encoding and delimiter.") from exc
    # The byte-range picker uses zero-based positions for direct array indexing.
    return {**header_mapping(header, paper_codes=paper_codes, col=col), "fields": _mapping(header),
            "separator": sep, "encoding": encoding, "has_header": not col, "header": header}


def _lines(stream):
    """Cap a physical row before the CSV reader allocates a list of fields."""
    while line := stream.readline(65537):
        if len(line) > 65536 or line.count('"') % 2:
            raise ValueError("Use a single line per measurement with at most 64 KiB. Check quoting.")
        yield line


def _strict_rows(path, start, stop, source_offset, encoding, sep, header, col, fields):
    rows = []
    # Preserve each row's position in a whole-second clock when selecting a
    # partial range. Only the neighboring time and group keys are compared.
    clock_fields = [j for field, j in fields.items() if field in
                    {"date", "time", "timestamp", "session", "animal_id"}]

    def clock_key(row):
        return tuple(row[j].strip() for j in clock_fields if j < len(row))

    def bookmark(row):
        index = fields.get("bookmark")
        return row[index].strip() if index is not None and index < len(row) else ""

    prior, following = [], []
    # Strings, Python tuples, parsed values and output arrays briefly overlap.
    memory_rows = int(psutil.virtual_memory().available * .6 / 1400)
    with path.open(encoding=encoding, newline="") as source:
        reader = csv.reader(_lines(source), delimiter=sep, strict=True)
        if not col:
            next(reader)
        previous = [(clock_key(row), bookmark(row))
                    for row in itertools.islice(reader, max(0, start - 1000), start)]
        for line, row in enumerate(itertools.islice(reader, None if stop is None else stop - start),
                                   start + 1 + int(not col)):
            if len(rows) >= MAX_ROWS:
                raise PartLimitError(f"Over {MAX_ROWS:,} source rows. " + SPLIT_HELP, MAX_ROWS)
            if len(rows) >= memory_rows:
                raise PartLimitError("Limited free RAM while reading the recording. " + SPLIT_HELP, memory_rows)
            while len(row) > len(header) and not row[-1].strip():
                row.pop()
            if len(row) != len(header):
                raise ValueError(f"Row {source_offset + line} has {len(row)} fields, "
                                 f"expected {len(header)}. Check delimiters.")
            if not rows:
                key = clock_key(row)
                for previous_key, mark in reversed(previous):
                    if previous_key != key:
                        break
                    prior.append(mark)
                prior.reverse()
            rows.append(tuple(row[i].strip() for i in fields.values()))
        if rows and stop and clock_fields:
            key = clock_key(row)
            for tail in itertools.islice(reader, 1000):
                if clock_key(tail) != key:
                    break
                following.append(bookmark(tail))
    if not rows:
        raise ValueError("No measurements in this row range. Check the header and start row.")
    if stop is not None and len(rows) != stop - start:
        raise ValueError(f"The selected range extends beyond the last data row ({start + len(rows):,}).")
    frame = pd.DataFrame(rows, columns=list(fields))
    frame.attrs["edge_counts"] = len(prior), len(following)
    if "bookmark" in fields:
        frame.attrs["edge_bookmarks"] = prior, following
    return frame


def _indexed_rows(path, start, stop, encoding, sep, header, col, fields):
    """Fast projection for plain rows with an already verified sample clock.

    The C parser can silently pad or discard fields when projecting columns.
    Check widths first, allowing DDMT's trailing separator. Leave quotes and
    unusual rows to the strict reader for exact parsing and row diagnostics.
    """
    if stop is None or stop - start > psutil.virtual_memory().available * .6 / 1400:
        return None
    skip = start + int(not col)
    width = len(header)
    with path.open(encoding=encoding, newline="") as source:
        for i, line in enumerate(itertools.islice(_lines(source), stop + int(not col))):
            if '"' in line or "\0" in line:
                return None
            if i >= skip:
                count = line.count(sep)
                if count != width - 1 and not (count == width and line.rstrip("\r\n").endswith(sep)):
                    return None
    selected = {pos: key for key, pos in fields.items() if key not in {"timestamp", "date", "time", "bookmark"}}
    try:
        frame = pd.read_csv(path, sep=sep, encoding=encoding, header=None, index_col=False,
                            usecols=sorted(selected), skiprows=skip, nrows=stop - start, dtype=str,
                            na_filter=False, skip_blank_lines=False)
    except (UnicodeError, ValueError):
        return None
    if len(frame) != stop - start:
        return None
    frame.rename(columns=selected, inplace=True)
    for name in frame:
        frame[name] = frame[name].str.strip()
    return frame


def _text_data(path, start, stop, paper_codes, notes, source_offset=0, event_used=None, *, indexed=False):
    encoding, sep, header, col = _text_layout(path)
    fields = _mapping(header)
    frame = _indexed_rows(path, start, stop, encoding, sep, header, col, fields) if indexed else None
    if frame is None:
        frame = _strict_rows(path, start, stop, source_offset, encoding, sep, header, col, fields)
    if "mag_x" in frame and all(frame[channel].eq("").all() for channel in MAG):
        frame = frame.drop(columns=MAG)
        notes.append("All magnetic axes were empty. Treated as absent.")
    for name in ACC + (MAG if "mag_x" in frame else []):
        values = frame[name]
        if sep != ",":
            values = values.str.replace(",", ".", regex=False)
        frame[name] = pd.to_numeric(values, errors="coerce").astype(float)
        bad = np.flatnonzero(~np.isfinite(frame[name]))
        if len(bad):
            raise ValueError(f"Invalid or missing {name} at data row {source_offset + start + int(bad[0]) + 1}. "
                             "Repair the measurement or split around it.")
    _text_annotations(frame, header, fields, paper_codes, notes, source_offset, start, event_used,
                      parse_clock=not indexed)
    if "vedba" in fields:
        values = frame.pop("vedba")
        if sep != ",":
            values = values.str.replace(",", ".", regex=False)
        values = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
        bad = np.flatnonzero(~np.isfinite(values) | (values < 0))
        if len(bad):
            notes.append(f"DDMT VeDBA unavailable. {len(bad):,} invalid values in this selection, "
                         f"first at data row {source_offset + start + int(bad[0]) + 1:,}. Studio can calculate VeDBA.")
        else:
            frame["vedba_ddmt"] = values
    return frame, header, col


def _text_annotations(frame, header, fields, paper_codes, notes, source_offset, start, event_used=None,
                      *, parse_clock=True):
    """Interpret labels, recording IDs and timestamps identically during scans and imports."""
    # A crop with no annotations must not activate event codes that the
    # original import explicitly ignored in favour of the text labels.
    if event_used is None:
        event_used = "event" in fields and ("label" not in frame or bool(frame.label.eq("").all()))
    frame.attrs["event_used"] = event_used
    if event_used:
        event = frame["event"]
        if paper_codes:
            code = pd.to_numeric(event.str.replace(",", ".", regex=False), errors="coerce")
            if not code.isin(range(len(BEHAVIORS) + 1)).all():
                raise ValueError("Study Marked event codes must be integers 0–8. Disable paper mapping for other codes.")
            mapping = {i: name if name != "Other" else "" for i, name in enumerate(BEHAVIORS, 1)}
            frame["label"] = code.map({0: "", **mapping})
        else:
            event = event.str.replace(r"^(\d+)[.,]0+$", r"\1", regex=True)
            frame["label"] = event.mask(event == "0", "")
            notes.append("Marked event codes retained as labels. Zero means unlabelled.")
    if "session" in fields and _key(header[fields["session"]]) == "filename" and "animal_id" not in fields:
        stems = frame["session"].str.replace(r"(?i)\.(?:txt|csv)$", "", regex=True)
        if stems.str.fullmatch(IDENTITY).all():
            frame["animal_id"] = stems.str.extract(IDENTITY)["animal"].str.upper()
    if not parse_clock:
        return
    if "timestamp" not in fields and "date" in fields and "time" in fields:
        frame["timestamp"] = frame["date"] + " " + frame["time"]
    elif "timestamp" not in fields and ("date" in fields or "time" in fields):
        raise ValueError("Provide both Date and Time, a full Timestamp, or omit both and specify source Hz.")
    if "timestamp" in frame:
        text = frame["timestamp"].str.replace(",", ".", regex=False)
        first = text.iloc[0]
        if re.match(r"^\d{4}-\d\d-\d\d[T ]", first):
            fmt = "ISO8601"
        elif re.match(r"^\d{1,2}/\d{1,2}/\d{4} ", first):
            fmt = "%d/%m/%Y %H:%M:%S" + (".%f" if "." in first else "")
        else:
            fmt = "mixed"
        offsets = text.str.contains(r"(?:Z|[+-]\d\d:?\d\d)$")
        if offsets.any() and not offsets.all():
            raise ValueError("Some timestamps lack UTC offsets. Use a consistent time zone convention.")
        if offsets.any():
            notes.append("Explicit UTC offsets converted to UTC. Verify the logger's time zone.")
        if fmt == "mixed" and text.str.match(r"^\d{1,2}:").any():
            raise ValueError("Missing calendar date in timestamp. Include both date and time.")
        times = pd.to_datetime(text, format=fmt, dayfirst=fmt == "mixed", errors="coerce", utc=True)
        bad = np.flatnonzero(times.isna())
        if len(bad):
            raise ValueError(f"Invalid timestamp at data row {source_offset + start + int(bad[0]) + 1}. "
                             "Use ISO 8601 or DD/MM/YYYY and HH:MM:SS.sss.")
        frame["timestamp"] = times.dt.tz_localize(None).astype("datetime64[ns]")


def _take(count, start, stop, context=False):
    stop = count if stop is None else stop
    if not 0 <= start < stop <= count:
        raise ValueError(f"Choose a non-empty range within the {count:,} source rows.")
    if stop - start > MAX_ROWS:
        raise PartLimitError(f"Over {MAX_ROWS:,} source rows. " + SPLIT_HELP, MAX_ROWS)
    return slice(max(0, start - 1000), min(count, stop + 1000)) if context else slice(start, stop)


def _trim_clock(frame, take, start, stop):
    left = start - take.start
    right = len(frame) if stop is None else stop - take.start
    clock = frame.timestamp.to_numpy()
    before = sum(1 for _ in itertools.takewhile(clock[left].__eq__, clock[:left][::-1]))
    after = sum(1 for _ in itertools.takewhile(clock[right - 1].__eq__, clock[right:]))
    result = frame.iloc[left:right].reset_index(drop=True)
    result.attrs["edge_counts"] = before, after
    return result


def _rtc(values):
    """Decode little calendar fields stored as s, m, h, day, month, year since 2000."""
    second, minute, hour, day, month, year = values.astype(int).T
    if ((second > 59) | (minute > 59) | (hour > 23) | (year > 99)).any():
        raise ValueError("Invalid logger clock. Export a checked timestamped recording in DDMT.")
    date = pd.to_datetime(dict(year=2000 + year, month=month, day=day,
                               hour=hour, minute=minute, second=second), errors="coerce")
    if date.isna().any():
        raise ValueError("Invalid logger date. Correct it or export a timestamped recording in DDMT.")
    return date.to_numpy(dtype="datetime64[ns]")


def _thumb_data(path, prefix, start, stop):
    """Read the 32 GB Thumb SPA profile only. Other sensor boards use other axes."""
    calibration = prefix[512:]
    factors = {b"R02": 0.000061, b"R04": 0.000122, b"R08": 0.000244, b"R16": 0.000732}
    scale = factors.get(calibration[122:125], factors.get(calibration[90:93]))
    length = path.stat().st_size - 1024
    if not scale or length <= 0 or length % 512 or calibration[448:449] == b"C":
        raise ValueError("Incomplete or unsupported SPA file. Export continuous text in DDMT.")
    take = _take(length // 512 * 38, start, stop, context=True)
    first = take.start // 38
    last = (take.stop + 37) // 38
    sectors = np.memmap(path, dtype="u1", mode="r", offset=1024, shape=(length // 512, 512))[first:last]
    if (sectors[:, 511] & 1).any():
        raise ValueError("SD reset flag in the selected sectors. Split the recording at resets in DDMT.")
    anchors = _rtc(sectors[:, :6])
    # Every sector carries 38 samples after a 12-byte header. The accelerometer
    # and magnetometer words use different byte orders on this board.
    dtype = np.dtype([("acc", "<i2", 3), ("mag", ">i2", 3), ("second", "u1")])
    records = sectors[:, 12:506].view(dtype)
    second = records["second"].astype(int)
    if (second > 59).any():
        raise ValueError("Invalid second markers in SPA data. Check the device type in DDMT.")
    offset = (second - sectors[:, :1]) % 60
    if (np.diff(offset, axis=1) < 0).any():
        raise ValueError("Inconsistent SPA clock. Export timestamped text in DDMT.")
    acc = records["acc"][:, :, [1, 0, 2]].astype(float) * [-scale, -scale, scale]
    mag = records["mag"][:, :, [1, 0, 2]].astype(float) / [-2200, 2200, 2200]
    data = np.trunc(np.concatenate([acc, mag], axis=2).reshape(-1, 6) * 4096) / 4096
    frame = pd.DataFrame(data, columns=ACC + MAG)
    frame["timestamp"] = (anchors[:, None] + offset.astype("timedelta64[s]")).ravel()
    part = frame.iloc[take.start % 38:take.stop - first * 38]
    return _trim_clock(part, take, start, stop)


def _binary_data(path, prefix, start, stop, thumb, notes):
    """Recognize actual Daily Diary/DDMT layouts by headers and exact byte count."""
    length = path.stat().st_size
    notes.append("Experimental binary import. Compare dates, axis signs, units and scale against a DDMT export.")
    if prefix[1006:1009] == b"SPA":
        if not thumb:
            raise ValueError("SPA detected. Confirm Thumb hardware only for a 32 GB Thumb logger. "
                             "For other boards, export text in DDMT.")
        frame = _thumb_data(path, prefix, start, stop)
        kind = "Wildbyte Daily Diary Thumb SPA"
    elif prefix[:2] == b"RS" and length >= 6 and length == 6 + 54 * int.from_bytes(prefix[2:6], "little"):
        count = (length - 6) // 54
        take = _take(count, start, stop, context=True)
        axes = np.memmap(path, dtype="<i4", mode="r", offset=6, shape=(10, count))
        clock = np.memmap(path, dtype="u1", mode="r", offset=6 + 40 * count, shape=(6, count))
        frame = pd.DataFrame(axes[:6, take].T / 4096, columns=ACC + MAG)
        frame["timestamp"] = _rtc(clock[:, take].T)
        frame = _trim_clock(frame, take, start, stop)
        kind = "DDMT RAW RS"
    elif (path.suffix.lower() == ".bin" and len(prefix) >= 8 and prefix[4:8] == b"\x0a\0\0\0"
          and length == 8 + 40 * int.from_bytes(prefix[:4], "little")):
        count = (length - 8) // 40
        take = _take(count, start, stop)
        values = np.memmap(path, dtype="<f4", mode="r", offset=8, shape=(count, 10))
        frame = pd.DataFrame(values[take, :6].astype(float), columns=ACC + MAG)
        notes.append("DDMT accel binary can contain smoothed acceleration and offset-corrected magnetometry. "
                     "Prefer original-axis text for comparing with paper scores.")
        kind = "DDMT accel binary"
    else:
        raise ValueError(BINARY_HELP)
    if not np.isfinite(frame[ACC + MAG]).all().all():
        raise ValueError("Missing or non-finite binary sensor readings. Check the input in DDMT.")
    return frame, kind


def _whole_seconds(frame, times, delta, boundary, start, rate_hz, notes):
    """Keep source order, including repeated seconds in overlapping DDMT bookmarks."""
    # Include the rest of a second at each part boundary. Context rows
    # determine fractional positions only and never enter feature extraction.
    prior, following = frame.attrs.get("edge_counts", (0, 0))
    changes = np.flatnonzero((delta != 0) | boundary)
    blocks = changes + prior
    blocks[0] = 0
    end = prior + len(frame) + following
    counts = np.diff(np.r_[blocks, end])
    nominal = rate_hz or float(np.median(counts))
    if not rate_hz and nominal < 2:
        raise ValueError("Whole-second clock. Specify the source sampling rate in Hz.")

    # A single crowded second in a long deployment is evidence to review.
    # The observed count, rather than a global rate, sets its spacing.
    if rate_hz:
        dense = counts > np.ceil(rate_hz)
    else:
        # Different animals or deployments in one file can have different
        # rates. Do not mistake the faster stream for a succession of overlaps.
        starts = boundary[changes]
        typical = nominal
        if starts[1:].any():
            typical = pd.Series(counts).groupby(starts.cumsum()).transform("median").to_numpy()
        dense = counts > np.minimum(1000, np.ceil(typical * 1.2))
    overlap = np.zeros(len(counts), dtype=bool)
    if ((delta < 0) & ~boundary).any():
        # A bookmark may begin several seconds before its predecessor ends.
        # The subsequent gap detector will also split at the reversed clock.
        keys = frame[["animal_id", "session", "timestamp"]].iloc[changes]
        overlap |= keys.duplicated().to_numpy()

    runs = blocks
    if "bookmark" in frame and dense.any():
        # A normal transition inside a second must not break the signal.
        # In a crowded second, keep separate clocks for distinct DDMT blocks.
        before, after = frame.attrs.get("edge_bookmarks", ([""] * prior, [""] * following))
        marks = np.concatenate((np.asarray(before, object), frame.bookmark.to_numpy(),
                                np.asarray(after, object)))
        cuts = np.flatnonzero((marks[1:] != marks[:-1]) & (marks[1:] != "") & (marks[:-1] != "")) + 1
        where = np.searchsorted(blocks, cuts, side="right") - 1
        selected = dense[where] & (blocks[where] != cuts)
        if selected.any():
            overlap[where[selected]] = True
            runs = np.sort(np.r_[blocks, cuts[selected]])
            local = cuts[selected] - prior
            boundary[local[(local > 0) & (local < len(frame))]] = True

    sizes = np.diff(np.r_[runs, end])
    origin = start - prior
    # A distinct bookmark outside this selection can be in the clock
    # margin. Only validate the streams which actually contribute data.
    first_run = np.searchsorted(runs, prior, side="right") - 1
    stop_run = np.searchsorted(runs, prior + len(frame))
    active = sizes[first_run:stop_run]
    if active.max() > (np.ceil(rate_hz) if rate_hz else 1000):
        i = first_run + int(np.argmax(active))
        stamp = pd.Timestamp(times[max(0, runs[i] - prior)])
        reason = (f"Source Hz was set to {rate_hz:g}. Clear Source Hz to use observed counts "
                  "or check the source rate." if rate_hz else
                  "Studio supports up to 1,000 Hz. Check the time column and separate overlapping sessions.")
        raise ValueError(f"{stamp} has {sizes[i]:,} measurements in one second at original data rows "
                         f"{origin + runs[i] + 1:,}–{origin + runs[i] + sizes[i]:,}. {reason}")

    examples = []
    for i in np.flatnonzero(dense | overlap)[:8]:
        first = int(origin + blocks[i] + 1)
        examples.append(dict(timestamp=pd.Timestamp(times[changes[i]]).isoformat(), first_row=first,
                             last_row=first + int(counts[i]) - 1, rows=int(counts[i]),
                             reason="Possible bookmark overlap" if overlap[i] else "High sample count"))
    frame.attrs["clock_audit"] = dict(method="source_hz" if rate_hz else "observed_counts",
                                    nominal_hz=nominal, max_rows_per_second=int(counts.max()),
                                    dense_seconds=int(dense.sum()), overlap_seconds=int(overlap.sum()),
                                    examples=examples)
    notes.append("Approximate fractions reconstructed within whole seconds in source order.")
    if examples:
        notes.append(f"Retained {dense.sum():,} crowded seconds and {overlap.sum():,} possible overlaps. "
                     f"Check the clock audit starting at original data row {examples[0]['first_row']:,}.")
    offsets = np.arange(end) - np.repeat(runs, sizes)
    step = rate_hz or np.repeat(sizes, sizes)
    times += np.rint(offsets * 1e9 / step).astype(np.int64)[prior:prior + len(frame)]


def _clock(frame, rate_hz, start, notes, indexed_clock=None):
    """Return integer nanoseconds, segment boundaries and descriptive source Hz."""
    if indexed_clock is not None:
        # The verified import clock preserves fractional positions even
        # when a crop of whole-second DDMT data is too short to infer Hz.
        times, breaks, part_hz = indexed_clock
        if len(times) != len(frame):
            raise ValueError("Recording clock length mismatch. Re-import the source.")
        # Retain the original split points. An interval bounded by a few
        # samples near a gap can have a misleading median time step.
        edges = np.r_[0, breaks, len(frame)]
        intervals = np.delete(np.diff(times), breaks - 1)
        if not len(intervals):
            notes.append("Isolated samples only. Reporting the source part's median Hz.")
            return times, edges, part_hz, part_hz
        return times, edges, float(1e9 / intervals.mean()), float(1e9 / np.median(intervals))
    if "timestamp" not in frame:
        if rate_hz is None:
            raise ValueError("No timestamps. Enter the source sampling rate in Hz or export date and time.")
        notes.append("Synthetic clock from source Hz, starting at 1970-01-01. Recording gaps are unknown.")
        times = np.rint(np.arange(start, start + len(frame)) * (1e9 / rate_hz)).astype(np.int64)
    else:
        times = frame["timestamp"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
    boundary = (frame["animal_id"].ne(frame["animal_id"].shift()) |
                frame["session"].ne(frame["session"].shift())).to_numpy()
    delta = np.diff(times, prepend=times[0])
    repeats = ((delta == 0) & ~boundary).any() or any(frame.attrs.get("edge_counts", ()))
    if "timestamp" in frame and repeats and (times % 1_000_000_000 == 0).all():
        _whole_seconds(frame, times, delta, boundary, start, rate_hz, notes)
        delta = np.diff(times, prepend=times[0])
    # Find real gaps before estimating average rate. A single gap must not
    # trigger interpolation or change the rate of another recording.
    if boundary.sum() > MAX_SESSIONS:
        raise ValueError(f"Over {MAX_SESSIONS:,} sessions. Check animal IDs and row order.")
    edges = np.r_[np.flatnonzero(boundary), len(times)]
    jumps = (delta <= 0) & ~boundary
    for a, b in zip(edges, edges[1:]):
        d = delta[a + 1:b]
        positive = d[d > 0]
        if not len(positive):
            continue
        period = float(np.median(positive))
        near = positive[positive <= 150_000_000]
        nominal = 9 <= 1e9 / period <= 11
        if near.size > len(positive) / 2:
            nominal |= 9 <= 1e9 / near.mean() <= 11
        cutoff = 150_000_000 if nominal else 1.5 * period
        jumps[a + 1:b] |= d > cutoff
    if jumps.any():
        notes.append(f"Opened new sessions at {jumps.sum():,} gaps or repeated/backward clock readings.")
    edges = np.r_[np.flatnonzero(boundary | jumps), len(times)]
    if len(edges) - 1 > MAX_SESSIONS:
        raise ValueError(f"Over {MAX_SESSIONS:,} sessions. Check timestamp order and group contiguous rows by animal.")
    intervals = delta[~(boundary | jumps)]
    if not len(intervals):
        raise ValueError("No continuous measurements. Check animal IDs, session boundaries and timestamps.")
    average = float(1e9 / intervals.mean())
    median = float(1e9 / np.median(intervals))
    if rate_hz and abs(average / rate_hz - 1) > 0.2:
        raise ValueError(f"Detected {average:.2f} Hz, inconsistent with {rate_hz:g} Hz. "
                         "Check timestamps or leave source Hz blank.")
    return times, edges, average, median


def _grid_shape(times, boundaries, force_10hz=False):
    """Check session rates and count prepared samples without reading sensor channels."""
    sizes = np.diff(boundaries)
    duration = times[boundaries[1:] - 1] - times[boundaries[:-1]]
    rates = np.divide((sizes - 1) * 1e9, duration, out=np.zeros_like(duration, dtype=float), where=duration > 0)
    if ((sizes > 1) & ((rates < 0.99) | (rates > 1001))).any():
        raise ValueError("Check the time field and export a continuous 1–1000 Hz stream.")
    # A nominal 10 Hz Daily Diary clock can have substantial jitter. Preserve
    # all timestamps in the accepted band for the exact-elapsed feature engine.
    convert = (sizes > 1) & ((rates < 9 - 1e-6) | (rates > 11 + 1e-6) | force_10hz)
    counts = np.where(convert, duration // TARGET_NS + 1, sizes)
    if counts.sum() > MAX_ROWS:
        suggested = int(len(times) * MAX_ROWS / counts.sum())
        raise PartLimitError(f"Over {MAX_ROWS:,} rows after 10 Hz conversion. " + SPLIT_HELP, suggested)
    return rates, convert, counts


def _grid(frame, times, boundaries, force_10hz, notes):
    rates, convert, counts = _grid_shape(times, boundaries, force_10hz)
    if counts.sum() * 750 > psutil.virtual_memory().available * .6:
        raise PartLimitError("Limited free RAM for the prepared samples. " + SPLIT_HELP)
    if (convert & (rates < 9)).any():
        notes.append("Upsampling cannot restore fast movements. Validate accuracy at this source rate.")
    if (convert & (rates > 10.5)).any():
        notes.append("Applied a zero-phase 4.5 Hz low-pass filter before downsampling.")
    channels = ACC + (MAG if "mag_x" in frame else [])
    if "vedba_ddmt" in frame:
        channels.append("vedba_ddmt")
    values = frame[channels].to_numpy(dtype=float)
    labels = frame["label"].to_numpy()
    parts = []
    mixed_count = clipped_vedba = 0
    for i, (a, b) in enumerate(zip(boundaries, boundaries[1:])):
        source = times[a:b] - times[a]
        data, targets = values[a:b], labels[a:b]
        mixed = None
        if convert[i]:
            from .field_observations import resample_labels

            grid = np.arange(counts[i]) * TARGET_NS
            if rates[i] > 10.5:
                lowpass = butter(4, 4.5, fs=rates[i], output="sos")
                data = sosfiltfilt(lowpass, data, axis=0, padlen=min(len(data) - 1, 15))
            data = np.column_stack([np.interp(grid, source, col) for col in data.T])
            if "vedba_ddmt" in frame:
                # Zero-phase anti-aliasing can undershoot at sharp DDMT peaks.
                clipped_vedba += int((data[:, -1] < 0).sum())
                data[:, -1] = np.maximum(0., data[:, -1])
            # A nearest-sample lookup could silently skip a short label gap.
            targets, mixed = resample_labels(source, targets, grid, TARGET_NS)
        else:
            grid = source
        part = pd.DataFrame(data, columns=channels)
        part["timestamp"] = (grid + times[a]).astype("datetime64[ns]")
        part["session"] = f"{frame['session'].iat[a]}-{i + 1}"
        part["animal_id"] = frame["animal_id"].iat[a]
        part["label"] = targets
        if mixed is not None and mixed.any():
            part["label_mixed"] = mixed
            mixed_count += int(mixed.sum())
        # Match the elapsed-time model's VeDBA trace. Training recalculates
        # inside each partition to keep filter support within that partition.
        xyz = data[:, :3]
        if len(xyz) >= 5:
            xyz = savgol_filter(xyz, 5, 2, axis=0)
        left = np.searchsorted(grid, grid - 1_000_000_000)
        right = np.searchsorted(grid, grid + 1_000_000_000, side="right")
        prefix = np.vstack([np.zeros((1, 3)), np.cumsum(xyz, axis=0)])
        static = (prefix[right] - prefix[left]) / (right - left)[:, None]
        part["vedba"] = np.linalg.norm(xyz - static, axis=1)
        parts.append(part)
    action = "native" if not convert.any() else "resampled" if convert.all() else "mixed"
    result = pd.concat(parts, ignore_index=True)
    if clipped_vedba:
        notes.append(f"Clipped {clipped_vedba:,} negative filter undershoots in resampled DDMT VeDBA to zero.")
    if mixed_count:
        result["label_mixed"] = result["label_mixed"].eq(True)
        notes.append(f"Excluded {mixed_count:,} resampled intervals with conflicting labels from scoring and training.")
    return result, action, int(convert.sum())


def load_recording(path, rate_hz=None, *, start_row=0, stop_row=None, paper_codes=False,
                   thumb=False, force_10hz=False, source_offset=0, clock_sink=None, indexed_clock=None,
                   event_used=None):
    """Load a half-open, zero-based range of original rows, returning frame and audit."""
    path = Path(path)
    if path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError(f"Recording exceeds {MAX_FILE_BYTES // 1024**2} MiB. " + SPLIT_HELP)
    if rate_hz is not None and not 1 <= rate_hz <= 1000:
        raise ValueError("Source sampling rate must be 1–1000 Hz, or blank for automatic timing.")
    if start_row < 0 or start_row > MAX_FILE_BYTES or (stop_row is not None and
            (stop_row <= start_row or stop_row - start_row > MAX_ROWS)):
        raise ValueError("Invalid source row range. " + SPLIT_HELP)
    notes = []
    with path.open("rb") as source:
        prefix = source.read(1024)
    binary = path.suffix.lower() in {".bin", ".raw", ".ddmt"} or b"\x00" in prefix or prefix[1006:1009] == b"SPA"
    if binary:
        frame, kind = _binary_data(path, prefix, start_row, stop_row, thumb, notes)
    else:
        try:
            frame, header, col = _text_data(path, start_row, stop_row, paper_codes, notes, source_offset,
                                            event_used, indexed=indexed_clock is not None)
        except (UnicodeError, csv.Error) as exc:
            raise ValueError("Cannot read delimited text. Use UTF-8, check quoting or export with DDMT.") from exc
    if "mag_x" in frame and not frame[MAG].to_numpy().any():
        frame = frame.drop(columns=MAG)
        notes.append("All magnetometer values are zero. Treated as absent.")
    mapping = (_binary_mapping(kind, "mag_x" in frame) if binary else
               header_mapping(header, paper_codes=paper_codes, col=col, frame=frame))
    needs_id = "animal_id" not in frame
    if needs_id:
        frame["animal_id"] = path.stem
        notes.append("No animal ID. Confirm the biological individual before training.")
    if "session" not in frame:
        frame["session"] = path.stem
    if "label" not in frame:
        frame["label"] = ""
    if (frame["animal_id"] == "").any() or (frame["session"] == "").any():
        raise ValueError("Blank animal or recording identifiers. Fill them in before importing.")
    first = source_offset + start_row
    times, boundaries, hz, median = _clock(frame, rate_hz, first, notes, indexed_clock)
    if clock_sink is not None:
        clock_sink(times, boundaries)
    result, action, converted = _grid(frame, times, boundaries, force_10hz, notes)
    return result, {
        **mapping, "source_rows": len(frame), "rows": len(result),
        **({"clock_audit": frame.attrs["clock_audit"]} if "clock_audit" in frame.attrs else {}),
        "animals": result["animal_id"].unique().tolist(), "needs_id": needs_id,
        "sessions": len(boundaries) - 1,
        "start": result.timestamp.min().isoformat(), "end": result.timestamp.max().isoformat(),
        "rate_hz": round(hz, 6), "median_hz": round(median, 6), "target_hz": 10,
        "sampling": action, "resampled": bool(converted), "resampled_sessions": converted,
        "forced_grid": force_10hz, "has_mag": "mag_x" in frame,
        "labelled_rows": int((result.label != "").sum()),
        "event_used": frame.attrs.get("event_used"),
        "paper_codes": paper_codes, "start_row": first, "stop_row": first + len(frame),
        "raw_start": pd.Timestamp(times[0]).isoformat(), "raw_end": pd.Timestamp(times[-1]).isoformat(),
        "warnings": notes,
    }


def split_text(path, output, rows=250_000):
    """Stream a delimited recording into a new directory. Preserve exact line bytes."""
    path, output = Path(path), Path(output)
    if not 1 <= rows <= MAX_ROWS:
        raise ValueError(f"Choose 1–{MAX_ROWS:,} rows per part.")
    with path.open("rb") as source:
        prefix = source.read(1024)
        source.seek(0)
        if b"\0" in prefix or path.suffix.lower() in {".bin", ".raw"}:
            raise ValueError("Split binary data in DDMT and export each part separately.")
        _, _, names, col = _text_layout(path)
        _mapping(names)
        header = b"" if col else source.readline()
        output.mkdir(parents=True, exist_ok=False)
        part = None
        try:
            count = 0
            for index, line in enumerate(iter(lambda: source.readline(65537), b""), 1):
                if len(line) > 65536 or line.count(b'"') % 2:
                    raise ValueError(f"Use one sensor record per line, up to 64 KiB. Check row {index}.")
                if part is None or count >= rows or part.tell() + len(line) > MAX_FILE_BYTES:
                    if part is not None:
                        part.close()
                    part = (output / f"{path.stem}_from_{index:09d}{path.suffix}").open("xb")
                    part.write(header)
                    count = 0
                part.write(line)
                count += 1
            if part is None:
                raise ValueError("No sensor rows in this file.")
        finally:
            if part is not None:
                part.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Split a large one-row-per-line recording before import.")
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path, help="A new directory for the parts")
    parser.add_argument("--rows", type=int, default=250_000)
    args = parser.parse_args()
    try:
        split_text(args.source, args.output, args.rows)
    except (ValueError, csv.Error, OSError) as exc:
        parser.error(str(exc))
    print(f"Saved recording parts in {args.output}. Keep their animal IDs consistent.")
