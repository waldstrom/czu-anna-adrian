"""Stream the revised millisecond logger exports into an auditable dataset.

The spreadsheet supplies the behavior-code mapping. Marked event 0 and Other
are retained as unlabelled sensor context, never as a supervised target. Source
files and non-increasing clock segments remain separate recording supports;
biological DT identity, rather than the logger or file suffix, defines a fold.
No source rows are deduplicated, timestamps invented, or supplied smoothed
columns used in place of the raw axes.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import FIRST_COMPLETED, wait
from contextlib import contextmanager
import csv
from decimal import Decimal, InvalidOperation
import errno
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
from queue import Empty, Full
import re
import shutil
import sqlite3
import stat
import tempfile
from time import monotonic
import zipfile

import numpy as np
import pandas as pd

from .runtime import digest, write_json


PROFILE_ID = "red-deer-continuous-revision-v1"
RAW_AXES = ("Acc_x", "Acc_y", "Acc_z", "Mag_x", "Mag_y", "Mag_z")
REQUIRED_COLUMNS = ("Filename", *RAW_AXES, "Date", "Time hh:mm:ss.ddd", "Marked event")
OUTPUT_COLUMNS = ("Animal_ID", "Source_Animal_ID", "Recording_ID", "Timestamp", "Category",
                  "Marked_event_code", "Original_event_code", *RAW_AXES, "Source_file", "Source_line")
BOUNDARY_COLUMNS = ("source_file", "animal_id", "source_line", "previous_source_line",
                    "reason", "delta_seconds", "action")
BEHAVIORS = ("Vigilance", "Walking", "Running", "Foraging", "Resting", "Trotting", "Other", "Sleeping")
ANIMALS = tuple(f"DT{i}" for i in range(1, 8))
IDENTITY = re.compile(r"^(?P<logger>[0-9]+)_(?P<animal>DT[1-7])(?:_(?P<part>[0-9]+))?$", re.IGNORECASE)
MAX_SOURCE_BYTES = 8 * 1024 ** 3
MAX_WORKBOOK_BYTES = 16 * 1024 ** 2


def parse_event_code(value) -> int:
    """Read integer-valued decimal codes without truncating a fractional code."""
    try:
        number = Decimal(str(value).strip())
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"Marked event must be a finite integer-valued code, got {value!r}.") from exc
    if not number.is_finite() or number != number.to_integral_value() or number < 0 or number > 99:
        raise ValueError(f"Marked event must be a finite integer-valued code, got {value!r}.")
    return int(number)


def load_event_mapping(workbook_path) -> dict:
    """Read author-supplied behavior/code pairs, including single-cell CSV text."""
    from openpyxl import load_workbook
    path = Path(workbook_path)
    if not path.is_file() or path.stat().st_size > MAX_WORKBOOK_BYTES:
        raise ValueError("The revision behavior explanation workbook is missing or exceeds 16 MB.")
    with zipfile.ZipFile(path) as archive:
        if len(archive.infolist()) > 2048 or sum(info.file_size for info in archive.infolist()) > 64 * 1024 ** 2:
            raise ValueError("The explanation workbook is unexpectedly large after decompression.")
    names = {name.casefold(): name for name in BEHAVIORS}
    mapping = {}
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        for sheet in workbook:
            for row in sheet.iter_rows(values_only=True):
                values = [str(value).strip() for value in row if value is not None]
                candidates = [values] + [re.split(r"[,;\t]", value) for value in values]
                for fields in candidates:
                    fields = [field.strip() for field in fields if field.strip()]
                    if len(fields) != 2 or fields[0].casefold() not in names:
                        continue
                    code = parse_event_code(fields[1])
                    label = names[fields[0].casefold()]
                    if code == 0:
                        raise ValueError("Code 0 is reserved for unlabelled context in this revision.")
                    if code in mapping and mapping[code] != label:
                        raise ValueError(f"The explanation workbook assigns code {code} to more than one behavior.")
                    mapping[code] = label
    finally:
        workbook.close()
    if set(mapping.values()) != set(BEHAVIORS) or len(mapping) != len(BEHAVIORS):
        raise ValueError("The workbook must define each of the seven modeled behaviors and Other exactly once.")
    return {"codes": {0: "0", **mapping}, "workbook": path.name, "workbook_sha256": digest(path),
            "other_codes": [code for code, name in mapping.items() if name == "Other"],
            "unlabelled_output_code": 0}


def _file_identity(path):
    match = IDENTITY.fullmatch(Path(path).stem)
    if not match:
        raise ValueError(f"Revision TXT filename must identify a logger and biological DT1-DT7: {Path(path).name}.")
    return match["logger"], match["animal"].upper()


def discover_revision_inputs(repo_root=None) -> dict:
    """Cheap repository discovery; content hashes are computed only on import."""
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parent.parent
    directory = root / "example_data" / "revision-dataset"
    files = sorted(directory.glob("*.txt")) if directory.is_dir() else []
    workbook = root / "example_data" / "explanation_revision_data.xlsx"
    valid = bool(files) and workbook.is_file()
    return {"available": valid, "profile_id": PROFILE_ID,
            "paths": [str(path.resolve()) for path in files],
            "workbook_path": str(workbook.resolve()) if workbook.is_file() else None,
            "files": [{"name": path.name, "bytes": path.stat().st_size} for path in files],
            "file_count": len(files), "total_bytes": sum(path.stat().st_size for path in files),
            "reason": None if valid else "The revised TXT exports and explanation workbook are not both available."}


def _header(path):
    with Path(path).open("rb") as stream:
        preview = stream.read(65536)
    try:
        text, encoding = preview.decode("utf-8-sig"), "utf-8-sig"
    except UnicodeDecodeError:
        text, encoding = preview.decode("cp1252"), "cp1252"
    first = text.splitlines()[0] if text else ""
    delimiter = "\t" if "\t" in first else "," if "," in first else ";"
    with Path(path).open(encoding=encoding, newline="") as stream:
        names = [value.strip() for value in next(csv.reader(stream, delimiter=delimiter), [])]
    while names and not names[-1]:
        names.pop()
    if len(names) != len(set(names)) or any(not name for name in names):
        raise ValueError(f"Duplicate or empty internal headers in {Path(path).name}.")
    missing = sorted(set(REQUIRED_COLUMNS) - set(names))
    if missing:
        raise ValueError(f"Missing revision columns in {Path(path).name}: {', '.join(missing)}.")
    return names, delimiter, encoding


def _chunks(path, chunksize):
    names, delimiter, encoding = _header(path)
    selected = [names.index(column) for column in REQUIRED_COLUMNS]
    with Path(path).open(encoding=encoding, newline="") as stream:
        reader = csv.reader(stream, delimiter=delimiter)
        next(reader)
        rows, lines = [], []
        previous_line = reader.line_num
        for row in reader:
            start_line = previous_line + 1
            previous_line = reader.line_num
            if not row or all(not value.strip() for value in row):
                continue
            if reader.line_num != start_line:
                raise ValueError(f"Multiline sensor records are unsupported: {Path(path).name}, line {start_line}.")
            while len(row) > len(names) and not row[-1].strip():
                row.pop()
            if len(row) != len(names):
                raise ValueError(f"Wrong field count in {Path(path).name}, line {start_line}: {len(row)} instead of {len(names)}.")
            rows.append([row[index].strip() for index in selected])
            lines.append(start_line)
            if len(rows) >= chunksize:
                yield pd.DataFrame(rows, columns=REQUIRED_COLUMNS), np.asarray(lines, dtype=np.int64)
                rows, lines = [], []
        if rows:
            yield pd.DataFrame(rows, columns=REQUIRED_COLUMNS), np.asarray(lines, dtype=np.int64)


@contextmanager
def _inputs(paths, workbook_path):
    if isinstance(paths, (str, Path)):
        value = Path(paths)
        paths = sorted(path for path in value.iterdir() if path.is_file() and path.suffix.casefold() == ".txt") if value.is_dir() else [value]
    paths = [Path(path) for path in paths]
    worksheets = [path for path in paths if path.suffix.casefold() == ".xlsx"]
    if worksheets:
        if workbook_path is None:
            if len(worksheets) != 1:
                raise ValueError("Provide exactly one behavior explanation workbook with the TXT files.")
            workbook_path = worksheets[0]
        paths = [path for path in paths if path.suffix.casefold() != ".xlsx"]
    temporary = None
    archive_info = None
    try:
        if len(paths) == 1 and paths[0].suffix.casefold() == ".zip":
            archive_path = paths[0]
            temporary = Path(tempfile.mkdtemp(prefix="deer-revision-sources-"))
            with zipfile.ZipFile(archive_path) as archive:
                infos = archive.infolist()
                if len(infos) > 2048 or sum(info.file_size for info in infos) > MAX_SOURCE_BYTES:
                    raise ValueError("The revision archive exceeds its member or uncompressed-size limit.")
                selected, worksheets, basenames = [], [], set()
                for info in infos:
                    parts = PurePosixPath(info.filename).parts
                    if (not info.filename or "\\" in info.filename or "\x00" in info.filename
                            or info.filename.startswith("/") or ".." in parts or re.match(r"^[A-Za-z]:", info.filename)
                            or stat.S_ISLNK(info.external_attr >> 16) or info.flag_bits & 1):
                        raise ValueError("The revision archive contains an unsafe, encrypted or symbolic-link member.")
                    if info.is_dir():
                        continue
                    name = PurePosixPath(info.filename).name
                    relevant = name.lower().endswith(".txt") and IDENTITY.fullmatch(Path(name).stem)
                    worksheet = name.lower().endswith(".xlsx")
                    if not relevant and not worksheet:
                        continue
                    if name.casefold() in basenames:
                        raise ValueError("The revision archive contains colliding input filenames.")
                    basenames.add(name.casefold())
                    destination = temporary / name
                    with archive.open(info) as source, destination.open("xb") as target:
                        shutil.copyfileobj(source, target, length=1024 * 1024)
                    (selected if relevant else worksheets).append(destination)
                if workbook_path is None:
                    if len(worksheets) != 1:
                        raise ValueError("Include exactly one explanation workbook or provide its path explicitly.")
                    workbook_path = worksheets[0]
                paths = selected
            archive_info = {"filename": archive_path.name, "sha256": digest(archive_path),
                            "bytes": archive_path.stat().st_size}
        if not paths:
            raise ValueError("No revised logger TXT files were selected.")
        if workbook_path is None:
            candidates = [paths[0].parent / "explanation_revision_data.xlsx",
                          paths[0].parent.parent / "explanation_revision_data.xlsx"]
            workbook_path = next((path for path in candidates if path.is_file()), None)
        if workbook_path is None:
            raise ValueError("The explanation workbook is required to interpret Marked event codes.")
        if len({path.name.casefold() for path in paths}) != len(paths):
            raise ValueError("Input filenames must be unique, including case-insensitive Windows names.")
        for path in paths:
            if not path.is_file() or path.suffix.casefold() != ".txt":
                raise ValueError(f"Not a logger TXT file: {path.name}.")
            _file_identity(path)
        if sum(path.stat().st_size for path in paths) > MAX_SOURCE_BYTES:
            raise ValueError("The selected logger exports exceed 8 GB.")
        yield sorted(paths, key=lambda path: path.name.casefold()), Path(workbook_path), archive_info
    finally:
        if temporary is not None:
            shutil.rmtree(temporary, ignore_errors=True)


class _OverlapAudit:
    """Disk-backed first-observation index; memory is bounded by one chunk."""
    def __init__(self, directory):
        self.db = sqlite3.connect(str(directory / "overlap.sqlite"))
        self.db.execute("PRAGMA journal_mode=OFF")
        self.db.execute("PRAGMA synchronous=OFF")  # temporary, reproducible audit only
        self.db.execute("PRAGMA temp_store=MEMORY")
        self.db.execute("CREATE TABLE seen (animal TEXT, stamp INTEGER, sig BLOB, source TEXT, line INTEGER, code INTEGER, PRIMARY KEY(animal,stamp)) WITHOUT ROWID")
        self.db.execute("CREATE TEMP TABLE incoming (animal TEXT, stamp INTEGER, sig BLOB, source TEXT, line INTEGER, code INTEGER)")
        self.stream = (directory / "overlap_rows.csv").open("w", encoding="utf-8", newline="")
        self.writer = csv.writer(self.stream)
        self.writer.writerow(["animal_id", "timestamp_ns", "source_file", "source_line", "first_source_file", "first_source_line",
                              "same_raw_axes_as_first", "original_event_code", "first_original_event_code", "label_disagreement", "action"])
        self.rows = self.same_raw = self.label_disagreements = 0

    def add(self, animal, times, axes, source, lines, codes):
        axes = np.asarray(axes, dtype="<f8").copy()
        axes[axes == 0] = 0  # positive/negative zero have the same measured value
        records = [(animal, int(t), hashlib.sha256(row.tobytes()).digest(), source, int(line), int(code))
                   for t, row, line, code in zip(times, axes, lines, codes)]
        self.db.execute("DELETE FROM incoming")
        self.db.executemany("INSERT INTO incoming VALUES (?,?,?,?,?,?)", records)
        query = """WITH first_chunk AS (
          SELECT animal,stamp,MIN(line) AS line FROM incoming GROUP BY animal,stamp
        ) SELECT c.animal,c.stamp,c.source,c.line,COALESCE(s.source,f.source),COALESCE(s.line,f.line),
                 c.sig=COALESCE(s.sig,f.sig),c.code,COALESCE(s.code,f.code)
          FROM incoming c JOIN first_chunk k ON c.animal=k.animal AND c.stamp=k.stamp
          JOIN incoming f ON f.animal=k.animal AND f.stamp=k.stamp AND f.line=k.line
          LEFT JOIN seen s ON c.animal=s.animal AND c.stamp=s.stamp
          WHERE s.line IS NOT NULL OR c.line>f.line ORDER BY c.line"""
        for row in self.db.execute(query):
            disagreement = row[7] != row[8]
            self.writer.writerow([*row, int(disagreement), "retained in separate recording support"])
            self.rows += 1
            self.same_raw += int(row[6])
            self.label_disagreements += int(disagreement)
        self.db.execute("INSERT OR IGNORE INTO seen SELECT * FROM incoming ORDER BY line")
        self.db.commit()

    def close(self):
        self.stream.close()
        self.db.close()


def revision_csv_config():
    """Canonical raw sensor and elapsed-time interpretation of importer-produced CSVs."""
    return {"columns": {"animal_id": "Animal_ID", "label": "Category", "timestamp": "Timestamp",
                          "date": None, "time": None, "session": "Recording_ID",
                          "acc_x": "Acc_x", "acc_y": "Acc_y", "acc_z": "Acc_z",
                          "mag_x": "Mag_x", "mag_y": "Mag_y", "mag_z": "Mag_z", "supplied_vedba": None},
              "animal_id_policy": "literal", "expected_animals": 7, "sampling_hz": 10.,
              "timestamp_format": "ISO8601", "timestamp_policy": "exact_elapsed", "input_stage": "raw",
              "other_policy": "exclude", "unlabelled_policy": "context_only",
              "metadata": {"study_data_profile": PROFILE_ID, "dataset_name": "Revised continuous red-deer logger exports",
                           "raw_column_provenance_confirmed": False, "sampling_hz_confirmed": False,
                           "repeated_rows_policy": "retain_and_disclose", "label_arbitration_performed": False,
                           "timestamp_source": "Recorded Date + Time hh:mm:ss.ddd, preserved without reconstruction",
                           "sampling_rate_basis": "10 Hz is a declared processing reference; observed source intervals are audited and do not certify acquisition rate.",
                           "annotation_context_policy": "Marked event 0 and Other are unlabelled context; only seven explicit behavior labels supply targets."}}


def _profile(audit, csv_path):
    source = audit["source"]
    config = revision_csv_config()
    missing = sorted(set(ANIMALS) - set(audit["animals"]))
    reasons = (["Missing biological animals: " + ", ".join(missing)] if missing else [])
    if len(audit["class_counts"]) < 2:
        reasons.append("At least two labeled behavior classes are required.")
    return {"recognized": True, "profile_id": PROFILE_ID,
            "source": {**source, "csv_name": source["filename"], "csv_sha256": source["sha256"],
                       "csv_bytes": source["bytes"], "rows": audit["rows"], "delimiter": ",", "encoding": "utf-8"},
            "filename": Path(csv_path).name,
            "rows": audit["rows"], "row_count": audit["rows"], "animal_count": len(audit["animals"]),
            "animals": audit["animals"], "classes": sorted(audit["class_counts"]), "class_counts": audit["class_counts"],
            "unlabelled_rows": audit["unlabelled_rows"], "labelled_rows": audit["labelled_rows"],
            "columns": list(OUTPUT_COLUMNS), "delimiter": ",", "encoding": "utf-8",
            "identity": {"policy": "literal", "individual_count": len(audit["animals"]),
                         "logger_count": len({item["logger_id"] for item in audit["provenance"]["files"]}),
                         "crosswalk": [{"source_animal_id": item["logger_id"] + "_" + item["animal_id"],
                                        "animal_id": item["animal_id"], "logger_id": item["logger_id"], "source_file": item["filename"]}
                                       for item in audit["provenance"]["files"]], "identifiers_are_predictors": False},
            "config": config, "suggested_config": config, "timing": audit["timing"],
            "readiness": {"status": "needs_attention" if reasons else "ready", "can_run": not reasons, "reasons": reasons},
            "rows_transformed": True, "rows_dropped": 0, "timestamps_reconstructed": False,
            "warnings": ["Unlabelled/Other rows are retained for sensor context and excluded from targets, tuning scores, and evaluation.",
                         "File and clock boundaries remain separate; annotated label changes do not define recording boundaries.",
                         "Source clock timezone is unspecified; no timezone conversion is performed."]}


def _parse_source(source, output, mapping, chunksize, progress):
    counts, original_counts, intervals = Counter(), Counter(), Counter()
    unlabelled = resets = fraction_rows = gap_rows = 0
    with (output.open("w", encoding="utf-8", newline="") as stream,
          output.with_suffix(".boundaries.csv").open("w", encoding="utf-8", newline="") as boundary_stream):
        boundary_writer = csv.writer(boundary_stream)
        boundary_writer.writerow(BOUNDARY_COLUMNS)
        writer = csv.writer(stream)
        writer.writerow(OUTPUT_COLUMNS)
        logger, animal = _file_identity(source)
        before = source.stat()
        source_sha = digest(source)
        columns, delimiter, encoding = _header(source)
        info = {"filename": source.name, "sha256": source_sha, "bytes": before.st_size,
                "logger_id": logger, "animal_id": animal, "delimiter": delimiter, "encoding": encoding,
                "source_columns": columns, "ignored_derived_columns": [column for column in columns if column not in REQUIRED_COLUMNS],
                "rows": 0, "clock_segments": 1, "first_source_line": None, "last_source_line": None}
        previous_time, previous_line, segment = None, None, 0
        low = high = None
        for chunk, lines in _chunks(source, chunksize):
            source_ids = chunk["Filename"].str.extract(IDENTITY)
            bad_id = (source_ids["logger"].ne(logger) | source_ids["animal"].str.upper().ne(animal))
            if bad_id.any():
                raise ValueError(f"Filename identity differs from {source.name} at source line {int(lines[np.flatnonzero(bad_id.to_numpy())[0]])}.")
            try:
                parsed = pd.to_datetime(chunk["Date"] + " " + chunk["Time hh:mm:ss.ddd"],
                    format="%d/%m/%Y %H:%M:%S.%f", errors="raise")
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Invalid day-first fractional timestamp in {source.name}, source lines {int(lines[0])}-{int(lines[-1])}.") from exc
            time_ns = parsed.to_numpy(dtype="datetime64[ns]").astype(np.int64)
            code_map = {value: parse_event_code(value) for value in chunk["Marked event"].unique()}
            unknown = sorted(set(code_map.values()) - set(mapping["codes"]))
            if unknown:
                raise ValueError(f"Unknown Marked event codes in {source.name}: {unknown}; check the explanation workbook.")
            original = chunk["Marked event"].map(code_map).to_numpy(dtype=np.int64)
            effective = np.where(np.isin(original, [0, *mapping["other_codes"]]), 0, original)
            labels = pd.Series(effective).map(mapping["codes"]).to_numpy()
            axes = chunk[list(RAW_AXES)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
            if not np.isfinite(axes).all():
                index = np.argwhere(~np.isfinite(axes))[0]
                raise ValueError(f"Non-finite or invalid raw {RAW_AXES[int(index[1])]} in {source.name}, source line {int(lines[int(index[0])])}.")
            deltas = np.diff(time_ns, prepend=time_ns[0] if previous_time is None else previous_time)
            breaks = deltas <= 0
            if previous_time is None:
                breaks[0] = False
            segments = segment + np.cumsum(breaks)
            for index in np.flatnonzero(breaks):
                boundary_writer.writerow([source.name, animal, int(lines[index]),
                    int(lines[index - 1]) if index else previous_line,
                    "repeated timestamp" if deltas[index] == 0 else "clock moved backwards",
                    float(deltas[index] / 1e9), "retain rows and start a separate recording support"])
            positive = deltas[deltas > 0]
            if len(positive):
                unique, frequencies = np.unique(positive, return_counts=True)
                intervals.update({int(key): int(value) for key, value in zip(unique, frequencies)})
                gap_rows += int((positive > 1_000_000_000).sum())
            recording = (source.stem if not segments[-1] else pd.Series(segments).map(
                {n: source.stem if n == 0 else f"{source.stem}|clock:{n + 1}" for n in np.unique(segments)}))
            timestamp_text = parsed.astype(str).str.replace(" ", "T", regex=False)
            result = pd.DataFrame({"Animal_ID": animal, "Source_Animal_ID": logger + "_" + animal,
                "Recording_ID": recording, "Timestamp": timestamp_text, "Category": labels,
                "Marked_event_code": effective, "Original_event_code": original,
                **{column: chunk[column] for column in RAW_AXES}, "Source_file": source.name, "Source_line": lines})
            writer.writerows(result[list(OUTPUT_COLUMNS)].itertuples(index=False, name=None))
            unlabelled += int((effective == 0).sum())
            resets += int(breaks.sum())
            fraction_rows += int(chunk["Time hh:mm:ss.ddd"].str.contains(r"\.\d+", regex=True).sum())
            for code, count in pd.Series(original).value_counts(sort=False).items():
                original_counts[int(code)] += int(count)
                if code and code not in mapping["other_codes"]:
                    counts[mapping["codes"][int(code)]] += int(count)
            info["rows"] += len(chunk)
            info["first_source_line"] = info["first_source_line"] or int(lines[0])
            info["last_source_line"] = int(lines[-1])
            low = int(time_ns.min()) if low is None else min(low, int(time_ns.min()))
            high = int(time_ns.max()) if high is None else max(high, int(time_ns.max()))
            previous_time, previous_line, segment = int(time_ns[-1]), int(lines[-1]), int(segments[-1])
            if progress:
                progress(info["rows"])
        if not info["rows"]:
            raise ValueError(f"The source file contains no sensor records: {source.name}.")
        after = source.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError(f"Source changed while importing {source.name}; its partial import was discarded.")
        info.update(clock_segments=segment + 1, first_timestamp=pd.Timestamp(low).isoformat(),
                    last_timestamp=pd.Timestamp(high).isoformat(), source_clock_span_seconds=(high - low) / 1e9)
    return {"file": info, "counts": counts, "original_counts": original_counts, "intervals": intervals,
            "unlabelled": unlabelled, "resets": resets,
            "fraction_rows": fraction_rows, "gap_rows": gap_rows}


def _import_workers(sources, chunksize):
    # Small uploads finish sooner in-process. On large ones, budget for each
    # Python/pandas process and its chunk of source strings and parsed arrays.
    from joblib import cpu_count
    import psutil

    total_bytes = sum(p.stat().st_size for p in sources)
    worker_bytes = 160 * 1024**2 + 3000 * chunksize
    return max(1, min(len(sources), cpu_count(), total_bytes // (8 * 1024**2),
                      psutil.virtual_memory().available // (2 * worker_bytes)))


# Initialized separately inside each loky worker when its pool starts.
_progress_queue = None


def _init_import_worker(progress_queue):
    global _progress_queue
    _progress_queue = progress_queue
    if progress_queue is not None:
        # Unsent intermediate counts may be discarded when a worker exits.
        # Its future carries the exact final row count or the parser error.
        progress_queue.cancel_join_thread()


def _parse_worker(index, source, output, mapping, chunksize):
    next_report = 0.

    def report(rows):
        nonlocal next_report
        current = monotonic()
        if current >= next_report:
            next_report = current + .5
            try:
                _progress_queue.put_nowait((index, rows))
            except Full:
                pass  # A busy progress display must never stall the parser.

    return _parse_source(source, output, mapping, chunksize, report if _progress_queue is not None else None)


def _parse_sources(sources, parts, mapping, chunksize, progress, max_workers=None):
    workers = _import_workers(sources, chunksize)
    if max_workers is not None:
        workers = min(workers, max_workers)
    counts = [0] * len(sources)
    finished = 0
    results = [None] * len(sources)
    if progress:
        execution = f"with {workers} parallel workers" if workers > 1 else "in one process"
        progress({"stage": "import_setup", "message": f"Reading {len(sources)} source files {execution}, up to {chunksize:,} rows per chunk.",
                  "workers": workers, "chunk_rows": chunksize, "completed": 0, "total": len(sources), "rows": 0})

    def update(index, rows, done=False):
        nonlocal finished
        counts[index] = rows
        finished += int(done)
        if progress:
            total_rows = sum(counts)
            message = (f"Imported {sources[index].name} ({rows:,} rows). {finished}/{len(sources)} files complete."
                       if done else f"Reading {sources[index].name} ({rows:,} rows so far).")
            progress({"stage": "importing", "event": "file_complete" if done else "file_progress",
                      "message": f"{message} {total_rows:,} rows across all files.",
                      "source_file": sources[index].name, "file_rows": rows, "completed": finished, "total": len(sources),
                      "rows": total_rows, "file_index": index + 1, "files_total": len(sources), "workers": workers})

    if workers == 1:
        for i, source in enumerate(sources):
            results[i] = _parse_source(source, parts[i], mapping, chunksize,
                                       (lambda rows: update(i, rows)) if progress else None)
            update(i, results[i]["file"]["rows"], done=True)
        return results

    # loky can spawn from Studio's server thread and from interactive Python
    # on Windows. Workers exchange small counts and paths, never sensor frames.
    from joblib.externals.loky import ProcessPoolExecutor
    from joblib.externals.loky.backend.context import get_context

    context = get_context("loky")
    messages = context.Queue(maxsize=2 * workers) if progress else None
    try:
        executor = ProcessPoolExecutor(
            max_workers=workers, context=context, initializer=_init_import_worker, initargs=(messages,),
            env={"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"})
        try:
            pending = {executor.submit(_parse_worker, i, source, parts[i], mapping, chunksize): i
                       for i, source in enumerate(sources)}
            while pending:
                completed, _ = wait(pending, timeout=.5, return_when=FIRST_COMPLETED)
                for future in completed:
                    index = pending.pop(future)
                    results[index] = future.result()
                    update(index, results[index]["file"]["rows"], done=True)
                if messages is not None:
                    while True:
                        try:
                            index, rows = messages.get_nowait()
                        except Empty:
                            break
                        if results[index] is None and rows > counts[index]:
                            update(index, rows)
        except BaseException:
            # Stop pending I/O before the parent removes the transactional folder.
            executor.shutdown(wait=True, kill_workers=True)
            raise
        executor.shutdown(wait=True)
    finally:
        if messages is not None:
            messages.close()
            messages.join_thread()
    return results


def _join_parts(parts, output):
    parts[0].replace(output)
    with output.open("ab") as joined:
        for part in parts[1:]:
            with part.open("rb") as stream:
                stream.readline()  # one header for the full imported table
                shutil.copyfileobj(stream, joined, length=1024 * 1024)
            part.unlink()


def _audit_candidates(temporary, files, parts, candidates, chunksize, progress, rows):
    # Strictly increasing timestamps in disjoint closed intervals prove that
    # no two rows can match. Recheck every candidate in original source order,
    # including all its earlier rows and reversals, against the same SQLite index.
    audit = _OverlapAudit(temporary)
    try:
        checked = 0
        to_check = sum(info["rows"] for info in files if info["filename"] in candidates)
        if progress:
            progress({"stage": "overlap_audit", "message": f"Checked recording intervals. {len(candidates)} files ({to_check:,} rows) require an overlap scan.",
                      "rows": rows, "completed": 0, "total": to_check})
        for info, part in zip(files, parts):
            if info["filename"] not in candidates:
                continue
            columns = ["Timestamp", *RAW_AXES, "Source_line", "Original_event_code"]
            with pd.read_csv(part, usecols=columns, chunksize=chunksize, dtype=str,
                             keep_default_na=False, na_filter=False) as reader:
                for chunk in reader:
                    times = pd.to_datetime(chunk["Timestamp"], format="ISO8601").to_numpy(dtype="datetime64[ns]").astype(np.int64)
                    axes = chunk[list(RAW_AXES)].apply(pd.to_numeric).to_numpy(dtype=float)
                    audit.add(info["animal_id"], times, axes, info["filename"],
                              chunk["Source_line"].to_numpy(dtype=np.int64), chunk["Original_event_code"].to_numpy(dtype=np.int64))
                    if progress:
                        checked += len(chunk)
                        progress({"stage": "overlap_audit", "source_file": info["filename"],
                                  "message": f"Checking repeated timestamps in {info['filename']}. Scanned {checked:,}/{to_check:,} candidate rows.",
                                  "completed": checked, "total": to_check, "rows": rows})
        return {"repeated_animal_timestamp_rows": audit.rows, "same_raw_axes_as_first_rows": audit.same_raw,
                "original_label_disagreement_rows": audit.label_disagreements,
                "comparison_basis": "Every later record at an animal timestamp is compared with its first observed record; all source files and lines are listed. No records are removed."}
    finally:
        audit.close()


def import_revision_dataset(paths, output_csv, workbook_path=None, *, progress=None, chunksize=50000, max_workers=None) -> dict:
    """Import TXT paths/a directory/a secure ZIP; retain all sensor rows.

    Returns ``csv_path``, ``profile``, ``provenance``, ``audit`` and sidecar paths.
    The caller can persist the returned profile with its ordinary dataset record.
    A partial animal set can be inspected, but its profile blocks the seven-animal
    revision run. Existing destinations are never overwritten.
    """
    if max_workers is not None and (type(max_workers) is not int or max_workers < 1):
        raise ValueError("max_workers must be a positive integer.")
    if isinstance(chunksize, bool) or not isinstance(chunksize, int) or not 1 <= chunksize <= 250000:
        raise ValueError("chunksize must be an integer from 1 to 250,000.")
    target = Path(output_csv).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    sidecars = {"audit": target.with_name(target.stem + ".revision-import.json"),
                "overlaps": target.with_name(target.stem + ".overlap-rows.csv"),
                "boundaries": target.with_name(target.stem + ".recording-boundaries.csv")}
    if any(path.exists() for path in [target, *sidecars.values()]):
        raise FileExistsError("The import destination or its audit sidecars already exist; use a new dataset folder.")
    temporary = Path(tempfile.mkdtemp(prefix=".revision-import-", dir=target.parent))
    published = []
    try:
        with _inputs(paths, workbook_path) as (sources, workbook, archive):
            mapping = load_event_mapping(workbook)
            parts = [temporary / f"part-{index}.csv" for index in range(len(sources))]
            parsed = _parse_sources(sources, parts, mapping, chunksize, progress, max_workers)
            files = [item["file"] for item in parsed]
            counts, original_counts, animal_counts, coverage, intervals = (Counter() for _ in range(5))
            rows = unlabelled = fraction_rows = resets = gap_rows = 0
            for item in parsed:
                animal, n = item["file"]["animal_id"], item["file"]["rows"]
                rows += n
                animal_counts[animal] += n
                unlabelled += item["unlabelled"]
                fraction_rows += item["fraction_rows"]
                resets += item["resets"]
                gap_rows += item["gap_rows"]
                counts.update(item["counts"])
                original_counts.update(item["original_counts"])
                intervals.update(item["intervals"])
                coverage.update({(animal, label): count for label, count in item["counts"].items()})
                if item["unlabelled"]:
                    coverage[animal, "0"] += item["unlabelled"]
            interval_overlaps = []
            candidates = {f["filename"] for f in files if f["clock_segments"] > 1}
            for i, left in enumerate(files):
                for right in files[i + 1:]:
                    if left["animal_id"] == right["animal_id"] and max(left["first_timestamp"], right["first_timestamp"]) <= min(left["last_timestamp"], right["last_timestamp"]):
                        candidates.update((left["filename"], right["filename"]))
                        interval_overlaps.append({"animal_id": left["animal_id"], "file_a": left["filename"], "file_b": right["filename"],
                                                  "action": "retain files as separate recording supports; all remain grouped by animal"})
            overlap_summary = _audit_candidates(temporary, files, parts, candidates, chunksize, progress, rows)
            output = temporary / "input.csv"
            if progress:
                repeats = overlap_summary["repeated_animal_timestamp_rows"]
                progress({"stage": "assembling_csv", "rows": rows, "completed": 0, "total": len(files),
                          "message": f"Overlap audit found {repeats:,} repeated timestamp rows. Joining {len(files)} file parts in source order and writing recording boundaries."})
            _join_parts(parts, output)
            _join_parts([part.with_suffix(".boundaries.csv") for part in parts], temporary / "boundaries.csv")
            interval_count = sum(intervals.values())
            def quantile(q):
                if not interval_count:
                    return None
                threshold, cumulative = q * (interval_count - 1), 0
                for value, count in sorted(intervals.items()):
                    if cumulative + count > threshold:
                        return value / 1e6
                    cumulative += count
            timing = {"policy": "exact_elapsed", "timestamp_source": "Date + Time hh:mm:ss.ddd",
                      "date_order": "day-first", "source_timezone": "unspecified; no conversion",
                      "timestamps_reconstructed": False, "fractional_timestamp_rows": fraction_rows,
                      "positive_within_file_intervals": interval_count,
                      "observed_interval_ms_p05": quantile(.05), "observed_interval_ms_median": quantile(.5),
                      "observed_interval_ms_p95": quantile(.95), "gaps_over_one_second": gap_rows,
                      "interval_summary_method": "Empirical lower-order quantiles of all positive within-file timestamp intervals, including gaps.",
                      "non_increasing_clock_boundaries": resets, "declared_processing_reference_hz": 10.,
                      "physical_sampling_rate_verified": False,
                      "note": "Fractional timestamps are preserved. Their spacing is observed evidence, not verification of the logger's physical acquisition clock."}
            provenance = {"source_kind": "revision_logger_texts", "profile_id": PROFILE_ID, "files": files,
                          "class_mapping": {str(key): value for key, value in mapping["codes"].items()},
                          "workbook": mapping["workbook"], "workbook_sha256": mapping["workbook_sha256"],
                          "other_codes_mapped_to_zero": mapping["other_codes"], "archive": archive,
                          "source_rows_retained": rows, "rows_dropped": 0, "timestamps_reconstructed": False,
                          "derived_input_columns_used": False, "file_boundaries_preserved": True}
            if progress:
                progress({"stage": "import_checksum", "rows": rows,
                          "message": f"Computing SHA-256 of the assembled CSV ({output.stat().st_size:,} bytes) and writing its import audit."})
            audit = {"schema_version": 1, "profile_id": PROFILE_ID, "source": {"filename": target.name, "sha256": digest(output), "bytes": output.stat().st_size},
                     "rows": rows, "labelled_rows": rows - unlabelled, "unlabelled_rows": unlabelled,
                     "animals": sorted(animal_counts), "animal_row_counts": dict(animal_counts), "class_counts": dict(counts),
                     "original_code_counts": {str(key): value for key, value in original_counts.items()},
                     "coverage": [{"animal_id": animal, "label": label, "rows": count} for (animal, label), count in sorted(coverage.items())],
                     "timing": timing, "overlaps": overlap_summary, "file_interval_overlaps": interval_overlaps,
                     "provenance": provenance,
                     "artifacts": {key: path.name for key, path in sidecars.items()},
                     "target_policy": "Only seven explicit behavior classes provide target windows; code 0 and Other provide sensor context only."}
            profile = _profile(audit, target)
            write_json(temporary / "audit.json", {**audit, "profile": profile})
            for source, destination in [(temporary / "overlap_rows.csv", sidecars["overlaps"]),
                                        (temporary / "boundaries.csv", sidecars["boundaries"]),
                                        (temporary / "audit.json", sidecars["audit"]), (output, target)]:
                # A same-volume hard link publishes an already closed complete
                # file without recopying a potentially gigabyte-sized CSV.
                # Both paths are generated by us; no source paths are followed.
                try:
                    os.link(source, destination)
                    published.append(destination)
                except OSError as exc:
                    if exc.errno not in {errno.EXDEV, errno.ENOTSUP, errno.ENOSYS, errno.EPERM, errno.EACCES}:
                        raise
                    with source.open("rb") as incoming, destination.open("xb") as outgoing:
                        published.append(destination)
                        shutil.copyfileobj(incoming, outgoing, length=1024 * 1024)
            if progress:
                progress({"stage": "import_complete", "rows": rows, "completed": len(files), "total": len(files),
                          "message": f"Saved the CSV and three audit files. {rows:,} rows across {len(animal_counts)} animals, including {unlabelled:,} unlabelled rows. CSV SHA-256 {audit['source']['sha256']}."})
            return {"csv_path": str(target), "profile": profile, "provenance": provenance, "audit": audit,
                    "sidecars": {key: str(path) for key, path in sidecars.items()}}
    except Exception:
        for path in published:
            path.unlink(missing_ok=True)
        raise
    finally:
        shutil.rmtree(temporary, ignore_errors=True)
