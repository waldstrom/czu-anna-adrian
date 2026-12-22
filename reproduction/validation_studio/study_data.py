"""Read-only profiling and exact-member import for the labelled deer export.

The profile describes evidence in the file and proposes the explicitly chosen
within-second approximation. Import leaves the source bytes unchanged; derived
timelines retain every row and label and disclose their assumptions and line
numbers. No helper concatenates ZIP members, drops rows, or certifies logger rate.
Unknown CSV schemas continue through the ordinary Studio importer unchanged.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import errno
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import tempfile
import zipfile

import numpy as np
import pandas as pd


PROFILE_ID = "red-deer-logger-individual-v2"
MAX_BYTES = 512 * 1024 * 1024
ARCHIVE_SHA256 = "0562c086196d18548314cdea7d99e556f5620231d69e49b4e6545a60fca2ae4c"
AGGREGATE_SHA256 = "22a4f12db4b27f8383a2f99de2b27de982b9906d91c4c2444147903dc7ff86f7"
RAW_AXES = ["Acc_x", "Acc_y", "Acc_z", "Mag_x", "Mag_y", "Mag_z"]
REQUIRED_COLUMNS = ["Animal_ID", "Category", "Date", "Time hh:mm:ss", *RAW_AXES]
DERIVED_COLUMNS = ["Acc_x sm", "Acc_y sm", "Acc_z sm", "VeDBA", "Mag X smoothed",
                   "Mag Y smoothed", "Mag Z smoothed", "VeDBA smoothed"]
IDENTITY = re.compile(r"^(?P<logger_id>[0-9]+)_(?P<animal_id>DT[1-9][0-9]*)$")


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _safe_member(info):
    name = info.filename
    parts = PurePosixPath(name).parts
    mode = info.external_attr >> 16
    return bool(name and "\\" not in name and "\x00" not in name and not name.startswith("/")
                and not re.match(r"^[A-Za-z]:", name) and ".." not in parts
                and not stat.S_ISLNK(mode) and not (info.flag_bits & 1))


def inspect_archive(path) -> dict:
    """Inventory a ZIP without extraction; suggest one exact aggregate member.

    The archive may include both logger exports and their aggregate. A unique
    XGB_all_logger.csv is preferred; a unique sole CSV is also selectable. Other
    multi-CSV archives require an explicit member. No member paths become disk
    paths. Unsafe/duplicate member names and oversized selected files are refused.
    """
    path = Path(path)
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("The input archive exceeds the 512 MB upload limit.")
    try:
        with zipfile.ZipFile(path) as archive:
            infos = archive.infolist()
            if len(infos) > 1024:
                raise ValueError("The archive has more than 1,024 members; select a CSV directly.")
            names = [i.filename for i in infos]
            if len(names) != len(set(names)):
                raise ValueError("The archive contains duplicate member names; an exact CSV cannot be selected unambiguously.")
            if any(not _safe_member(i) for i in infos):
                raise ValueError("The archive contains an unsafe, encrypted, or symbolic-link member.")
            members = [{"name": i.filename, "bytes": i.file_size, "compressed_bytes": i.compress_size,
                        "crc32": f"{i.CRC:08x}", "is_directory": i.is_dir(),
                        "selectable_csv": not i.is_dir() and i.filename.lower().endswith(".csv") and i.file_size <= MAX_BYTES}
                       for i in infos]
    except zipfile.BadZipFile as exc:
        raise ValueError("The selected file is not a valid ZIP archive.") from exc
    candidates = [m["name"] for m in members if m["selectable_csv"]]
    aggregates = [name for name in candidates if PurePosixPath(name).name.lower() == "xgb_all_logger.csv"]
    selected = aggregates[0] if len(aggregates) == 1 else candidates[0] if len(candidates) == 1 else None
    digest = _sha(path)
    return {"archive_name": path.name, "archive_bytes": path.stat().st_size, "archive_sha256": digest,
            "known_study_archive": digest == ARCHIVE_SHA256, "members": members,
            "csv_members": candidates, "suggested_csv_member": selected,
            "selection_required": selected is None, "concatenation_performed": False,
            "selection_note": "Select one CSV. The study aggregate already contains the four logger exports; importing all five would duplicate the data."}


def extract_archive_csv(path, destination, member=None) -> dict:
    """Stream precisely one ZIP CSV to the caller's destination, unchanged.

    ``destination`` is the full output file path chosen by the caller, never an
    archive member path. Existing files are not overwritten. The return value
    includes a local csv_path for the caller and path-free source provenance.
    """
    inventory = inspect_archive(path)
    selected = member if member is not None else inventory["suggested_csv_member"]
    if selected is None:
        raise ValueError("Choose an exact CSV member; this archive has no unambiguous aggregate.")
    if selected not in inventory["csv_members"]:
        raise ValueError("The selected member is not an available CSV within the 512 MB limit.")
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError("The selected import destination already exists.")
    fd, temporary = tempfile.mkstemp(prefix=".study-import-", suffix=".csv", dir=target.parent)
    size, digest = 0, hashlib.sha256()
    try:
        with os.fdopen(fd, "wb") as output, zipfile.ZipFile(path) as archive, archive.open(selected) as source:
            while block := source.read(1024 * 1024):
                size += len(block)
                if size > MAX_BYTES:
                    raise ValueError("The selected CSV exceeds the 512 MB extraction limit.")
                output.write(block)
                digest.update(block)
        if not size:
            raise ValueError("The selected CSV member is empty.")
        # link() creates the final file exclusively, so a concurrent writer cannot
        # be overwritten after the earlier existence check. Both paths are local.
        try:
            os.link(temporary, target)
        except OSError as exc:
            if exc.errno not in {errno.ENOTSUP, errno.EPERM, errno.EXDEV, errno.ENOSYS}:
                raise
            with target.open("xb") as output, open(temporary, "rb") as source:
                shutil.copyfileobj(source, output)
    finally:
        Path(temporary).unlink(missing_ok=True)
    provenance = {"source_kind": "zip_csv_member", "archive_name": inventory["archive_name"],
                  "archive_sha256": inventory["archive_sha256"], "archive_bytes": inventory["archive_bytes"],
                  "selected_member": selected, "csv_sha256": digest.hexdigest(), "csv_bytes": size,
                  "concatenation_performed": False, "rows_transformed": False,
                  "known_study_archive": inventory["known_study_archive"]}
    return {"csv_path": str(target), "selected_member": selected, "provenance": provenance}


def _csv_header(path):
    with Path(path).open("rb") as source:
        head = source.read(65536)
    try:
        text, encoding = head.decode("utf-8-sig", errors="strict"), "utf-8-sig"
    except UnicodeDecodeError:
        text, encoding = head.decode("cp1252"), "cp1252"
    try:
        delimiter = csv.Sniffer().sniff(text, delimiters=",;\t|").delimiter
    except csv.Error:
        delimiter = ","
    with Path(path).open(newline="", encoding=encoding) as source:
        header = next(csv.reader(source, delimiter=delimiter), [])
    return header, delimiter, encoding


def profile_csv(path, sampling_hz=10.0, *, chunksize=50000, timestamp_policy=None) -> dict:
    """Profile the complete known schema in bounded CSV chunks, without edits.

    All time-bucket and class counts include all chunks. Buckets spanning chunk
    boundaries are combined. Counts describe exported records, not verified
    independent samples or biological bouts; row counts divided by a nominal
    rate are deliberately not presented as measured observation duration.
    """
    path = Path(path)
    header, delimiter, encoding = _csv_header(path)
    if not set(REQUIRED_COLUMNS).issubset(header):
        return {"recognized": False, "profile_id": None, "suggested_config": None, "config": None,
                "readiness": {"status": "needs_confirmation", "can_run": True,
                              "reasons": ["This CSV does not match the study export schema. Ordinary column mapping and the full engine audit apply."]},
                "rows_transformed": False}
    if not np.isfinite(sampling_hz) or sampling_hz <= 0:
        raise ValueError("The candidate sampling rate must be finite and positive.")
    if timestamp_policy not in {None, "exact", "ordered_samples_within_second", "uniform_within_second"}:
        raise ValueError("Unknown study timestamp policy.")
    if len(header) != len(set(header)):
        raise ValueError("The study CSV contains duplicate column headers.")
    selected = [*REQUIRED_COLUMNS, *[c for c in ["Bookmark number", "Total secs", *DERIVED_COLUMNS] if c in header]]
    selected = list(dict.fromkeys(selected))
    row_count = invalid_dates = fractional = invalid_ids = total_secs_bad = total_secs_mismatch = 0
    identities, classes, animal_class = Counter(), Counter(), Counter()
    second_counts, exact_counts, source_runs, block_counts = Counter(), Counter(), Counter(), Counter()
    labels_by_second, bookmarks_by_second = defaultdict(set), defaultdict(set)
    previous_timestamp, backwards = {}, Counter()
    previous_pair, previous_block_key, block_number = None, None, 0
    block_ends = {}
    dates = defaultdict(set)
    date_ranges = {}
    numeric = {c: {"missing_or_nonnumeric": 0, "nonfinite": 0, "minimum": None, "maximum": None}
               for c in [*RAW_AXES, *[c for c in DERIVED_COLUMNS if c in header]]}
    preview = []
    with pd.read_csv(path, sep=delimiter, encoding=encoding, dtype=str, keep_default_na=False,
                     na_filter=False, usecols=selected, chunksize=chunksize) as reader:
        for chunk in reader:
            row_count += len(chunk)
            if len(preview) < 3:
                preview.extend(chunk.head(3 - len(preview)).to_dict("records"))
            animals = chunk["Animal_ID"]
            identities.update(animals.value_counts().to_dict())
            classes.update(chunk["Category"].value_counts().to_dict())
            animal_class.update(chunk.groupby(["Animal_ID", "Category"], sort=False).size().to_dict())
            invalid_ids += int((~animals.str.fullmatch(IDENTITY.pattern)).sum())
            stamp = chunk["Date"] + " " + chunk["Time hh:mm:ss"]
            has_fraction = chunk["Time hh:mm:ss"].str.contains(r"\.\d+", regex=True)
            parsed = pd.to_datetime(stamp, format="%d/%m/%Y %H:%M:%S", errors="coerce")
            if has_fraction.any():
                parsed.loc[has_fraction] = pd.to_datetime(stamp.loc[has_fraction], format="%d/%m/%Y %H:%M:%S.%f", errors="coerce")
            invalid_dates += int(parsed.isna().sum())
            fractional += int((parsed.notna() & parsed.ne(parsed.dt.floor("s"))).sum())
            if "Total secs" in chunk:
                total = pd.to_numeric(chunk["Total secs"], errors="coerce")
                clock = parsed.dt.hour * 3600 + parsed.dt.minute * 60 + parsed.dt.second + parsed.dt.microsecond / 1e6 + parsed.dt.nanosecond / 1e9
                total_secs_bad += int((~np.isfinite(total)).sum())
                total_secs_mismatch += int((total.notna() & parsed.notna() & ((total - clock).abs() > 1e-6)).sum())
            for column, stats in numeric.items():
                values = pd.to_numeric(chunk[column], errors="coerce")
                finite = values[np.isfinite(values)]
                stats["missing_or_nonnumeric"] += int(values.isna().sum())
                stats["nonfinite"] += int((~np.isfinite(values)).sum())
                if len(finite):
                    lo, hi = float(finite.min()), float(finite.max())
                    stats["minimum"] = lo if stats["minimum"] is None else min(stats["minimum"], lo)
                    stats["maximum"] = hi if stats["maximum"] is None else max(stats["maximum"], hi)
            work = pd.DataFrame({"animal": animals, "timestamp": parsed, "label": chunk["Category"],
                                 "bookmark": chunk["Bookmark number"] if "Bookmark number" in chunk else ""})
            valid = work.loc[work.timestamp.notna()].copy()
            valid["second"] = valid.timestamp.astype("int64") // 10**9
            exact_counts.update(valid.groupby(["animal", "timestamp"], sort=False).size().to_dict())
            second_counts.update(valid.groupby(["animal", "second"], sort=False).size().to_dict())
            for (animal, second, label), _ in valid.groupby(["animal", "second", "label"], sort=False).size().items():
                labels_by_second[(animal, second)].add(label)
            if "Bookmark number" in chunk:
                for (animal, second, bookmark), _ in valid.groupby(["animal", "second", "bookmark"], sort=False).size().items():
                    bookmarks_by_second[(animal, second)].add(bookmark)
            for animal, group in valid.groupby("animal", sort=False):
                times = group.timestamp
                changes = times.diff().dt.total_seconds()
                backwards[animal] += int((changes < 0).sum())
                if animal in previous_timestamp:
                    backwards[animal] += int(times.iloc[0] < previous_timestamp[animal])
                previous_timestamp[animal] = times.iloc[-1]
                dates[animal].update(times.dt.strftime("%Y-%m-%d").unique().tolist())
                lo, hi = times.min(), times.max()
                old = date_ranges.get(animal)
                date_ranges[animal] = (min(old[0], lo), max(old[1], hi)) if old else (lo, hi)
            # One operation per contiguous time/block run, not a Python loop for
            # every sensor row. Repeated second buckets remain visible.
            pair_changed = valid.animal.ne(valid.animal.shift()) | valid.second.ne(valid.second.shift())
            if len(valid):
                pair_changed.iloc[0] = (valid.animal.iloc[0], valid.second.iloc[0]) != previous_pair
                previous_pair = (valid.animal.iloc[-1], valid.second.iloc[-1])
            starts = valid.loc[pair_changed]
            source_runs.update(starts.groupby(["animal", "second"], sort=False).size().to_dict())
            block_changed = valid.animal.ne(valid.animal.shift()) | valid.bookmark.ne(valid.bookmark.shift()) | valid.label.ne(valid.label.shift())
            if len(valid):
                block_changed.iloc[0] = (valid.animal.iloc[0], valid.bookmark.iloc[0], valid.label.iloc[0]) != previous_block_key
                previous_block_key = (valid.animal.iloc[-1], valid.bookmark.iloc[-1], valid.label.iloc[-1])
            valid["block"] = block_changed.cumsum() + block_number
            if len(valid):
                block_number = int(valid.block.iloc[-1])
            counts = valid.groupby(["animal", "block", "second"], sort=False).size()
            block_counts.update(counts.to_dict())
            for (animal, block), group in valid.groupby(["animal", "block"], sort=False):
                lo, hi = int(group.second.min()), int(group.second.max())
                key = (animal, int(block))
                old = block_ends.get(key)
                block_ends[key] = (min(old[0], lo), max(old[1], hi)) if old else (lo, hi)
    crosswalk = []
    for source_id, count in sorted(identities.items()):
        match = IDENTITY.fullmatch(source_id)
        crosswalk.append({"source_animal_id": source_id, "animal_id": match["animal_id"] if match else None,
                          "logger_id": match["logger_id"] if match else None, "rows": count})
    histogram = Counter(second_counts.values())
    interior = Counter(n for (animal, block, second), n in block_counts.items()
                       if block_ends[(animal, block)][0] < second < block_ends[(animal, block)][1])
    by_animal = {}
    for animal in identities:
        counts = [n for (a, _), n in second_counts.items() if a == animal]
        by_animal[animal] = {"rows": identities[animal], "recorded_second_buckets": len(counts),
                            "histogram": {str(k): v for k, v in sorted(Counter(counts).items())},
                            "source_backwards_steps": backwards[animal],
                            "dates": sorted(dates[animal]),
                            "first_timestamp": str(date_ranges[animal][0]) if animal in date_ranges else None,
                            "last_timestamp": str(date_ranges[animal][1]) if animal in date_ranges else None}
    not_expected = [(key, n) for key, n in second_counts.items() if n != sampling_hz]
    duplicate_exact_buckets = sum(n > 1 for n in exact_counts.values())
    duplicate_exact_rows = sum(n for n in exact_counts.values() if n > 1)
    reconstruction_eligible = bool(row_count and not invalid_dates and not fractional and sampling_hz == int(sampling_hz)
                                   and not not_expected and not sum(backwards.values()))
    uniform_eligible = bool(row_count and not invalid_dates and not fractional)
    selected_policy = timestamp_policy or ("uniform_within_second" if not fractional else "exact")
    timing = {"timestamp_source": "Date + Time hh:mm:ss", "date_order": "day-first",
              "timestamp_parse_failures": invalid_dates, "fractional_timestamp_rows": fractional,
              "whole_second_timestamp_rows": row_count - invalid_dates - fractional,
              "candidate_sampling_hz": float(sampling_hz), "sampling_hz_verified": False,
              "total_secs_present": "Total secs" in header, "total_secs_invalid_rows": total_secs_bad,
              "total_secs_vs_clock_mismatches": total_secs_mismatch,
              "total_secs_provides_additional_precision": False if "Total secs" in header and not fractional and not total_secs_mismatch and not total_secs_bad else None,
              "animal_second_buckets": len(second_counts), "histogram": {str(k): v for k, v in sorted(histogram.items())},
              "buckets_not_expected": len(not_expected), "rows_in_nonexpected_buckets": sum(n for _, n in not_expected),
              "buckets_above_expected": sum(n > sampling_hz for n in second_counts.values()),
              "buckets_multiple_labels": sum(len(v) > 1 for v in labels_by_second.values()),
              "buckets_multiple_bookmarks": sum(len(v) > 1 for v in bookmarks_by_second.values()),
              "buckets_noncontiguous_in_source": sum(v > 1 for v in source_runs.values()),
              "duplicate_exact_timestamp_buckets": duplicate_exact_buckets, "rows_with_duplicate_exact_timestamp": duplicate_exact_rows,
              "source_backwards_steps": sum(backwards.values()),
              "source_blocks": block_number,
              "within_source_block_histogram": {str(k): v for k, v in sorted(Counter(block_counts.values()).items())},
              "interior_source_block_histogram": {str(k): v for k, v in sorted(interior.items())},
              "by_source_animal": by_animal,
              "ordered_samples_reconstruction_eligible": reconstruction_eligible,
              "uniform_within_second_eligible": uniform_eligible,
              "proposed_reconstruction_policy": selected_policy,
              "reconstruction_formula": ("original displayed second + original-order rank / actual row count in the animal + true-session + displayed-second bucket"
                  if selected_policy == "uniform_within_second" else "original displayed second + original-order rank / configured sampling_hz"
                  if selected_policy == "ordered_samples_within_second" else "Preserve original fractional timestamps without within-second allocation."),
              "reconstruction_uses_configured_hz_as_denominator": selected_policy == "ordered_samples_within_second",
              "repeated_rows_policy": "retain_and_disclose",
              "source_order_policy": "Preserve original CSV order within each bucket; use stable chronological order afterward.",
              "timestamps_reconstructed": False, "rows_dropped": 0,
              "interpretation": "Buckets count exported rows per animal and displayed clock second. Repeated sensor values may be real quantized measurements or overlapping exports; counts alone do not identify duplicate physical samples. Calendar spans and bucket counts are not verified observation durations."}
    reasons = []
    if not row_count:
        reasons.append("The study CSV has no records.")
    if invalid_ids:
        reasons.append(f"{invalid_ids:,} IDs do not match logger prefix + DT individual suffix.")
    if invalid_dates:
        reasons.append(f"{invalid_dates:,} day-first timestamps could not be parsed.")
    bad_raw = {c: v["nonfinite"] for c, v in numeric.items() if c in RAW_AXES and v["nonfinite"]}
    if bad_raw:
        reasons.append("Raw-axis columns contain missing, nonnumeric, or nonfinite values: " + str(bad_raw))
    if selected_policy == "uniform_within_second" and not uniform_eligible:
        reasons.append("Uniform-within-second approximation requires valid whole-second source timestamps; measured fractional times must not be overwritten by this policy.")
    if selected_policy == "exact" and duplicate_exact_buckets:
        reasons.append(f"{duplicate_exact_rows:,} rows share an animal timestamp; exact timing cannot treat them as unique measured subsecond samples.")
    if selected_policy == "ordered_samples_within_second" and not reconstruction_eligible:
        reasons.append("Strict ordered-sample reconstruction requires exactly the declared integer sample count in every second and chronological source order. The separately authorized uniform_within_second policy instead uses each bucket's actual count.")
    if selected_policy == "ordered_samples_within_second" and reconstruction_eligible and not reasons:
        status, can_run = "needs_confirmation", False
        reasons.append("Complete chronological second buckets meet the mechanical reconstruction checks, but the acquisition rate and native within-second order still require confirmation before choosing ordered_samples_within_second.")
    else:
        status, can_run = ("blocked", False) if reasons else ("ready", True)
    mapping = {"animal_id": "Animal_ID", "label": "Category", "timestamp": None,
               "date": "Date", "time": "Time hh:mm:ss", "session": None,
               **dict(zip(["acc_x", "acc_y", "acc_z", "mag_x", "mag_y", "mag_z"], RAW_AXES)),
               "supplied_vedba": "VeDBA" if "VeDBA" in header else None}
    config = {"columns": mapping, "animal_id_policy": "logger_individual_suffix", "expected_animals": 7,
              "sampling_hz": float(sampling_hz), "timestamp_format": "%d/%m/%Y %H:%M:%S" if not fractional else None,
              "timestamp_policy": selected_policy, "input_stage": "raw",
              "metadata": {"study_data_profile": PROFILE_ID, "raw_column_provenance_confirmed": False,
                           "sampling_hz_confirmed": False,
                           "timestamp_reconstruction_basis": ("Explicit user choice: distribute rows evenly within each displayed second and disclose the approximation."
                               if selected_policy == "uniform_within_second" else "The selected exact/strict policy is separate from the uniform approximation."),
                           "repeated_rows_policy": "retain_and_disclose",
                           "label_arbitration_performed": False,
                           "animal_identity_definition": "DT suffix = biological individual; numeric prefix = logger hardware. Source IDs remain unchanged."}}
    digest = _sha(path)
    return {"recognized": True, "profile_id": PROFILE_ID, "known_study_aggregate": digest == AGGREGATE_SHA256,
            "source": {"csv_name": path.name, "csv_sha256": digest, "csv_bytes": path.stat().st_size,
                       "rows": row_count, "delimiter": delimiter, "encoding": encoding},
            "suggested_config": config, "config": config,
            "identity": {"policy": "logger_individual_suffix", "crosswalk": crosswalk,
                         "individual_count": len({r["animal_id"] for r in crosswalk if r["animal_id"]}),
                         "logger_count": len({r["logger_id"] for r in crosswalk if r["logger_id"]}),
                         "invalid_id_rows": invalid_ids, "identifiers_are_predictors": False},
            "class_counts": dict(sorted(classes.items())),
            "animal_class_counts": [{"source_animal_id": a, "label": c, "rows": n} for (a, c), n in sorted(animal_class.items())],
            "sensor_columns": {"candidate_raw": RAW_AXES, "supplied_derived": [c for c in DERIVED_COLUMNS if c in header],
                               "numeric_audit": numeric, "raw_provenance_verified": False,
                               "note": "Column names distinguish original-axis and supplied smoothed streams. They do not prove upstream filtering history, units, sensor calibration, or the historical VeDBA formula. The revised engine derives its own declared VeDBA; this profile does not validate the supplied VeDBA column."},
            "timing": timing, "readiness": {"status": status, "can_run": can_run, "reasons": reasons,
                                             "scope": "Eligible under the explicitly selected timing policy, subject to the full engine audit. This is not verification of acquisition timing or raw provenance.",
                                             "notes": ["The user authorized an approximate within-second timeline and retaining repeated/overlapping rows. Exact source line numbers and assumptions are disclosed; no label arbitration is performed."] if selected_policy == "uniform_within_second" else []},
            "next_required_evidence": ["Original fractional times or acquisition sample counters would allow validation of the approximation, but are not a prerequisite under the authorized uniform_within_second policy.",
                                       "Overlapping bookmarks and conflicting labels remain flagged and retained, as instructed; their annotation interpretation is not resolved by the approximation.",
                                       "Confirm upstream filtering provenance when interpreting the original-axis columns scientifically."],
            "preview": preview, "rows_transformed": False, "rows_dropped": 0,
            "row_retention": {"source_rows": row_count, "retained_rows": row_count, "dropped_rows": 0,
                              "deduplicated_rows": 0, "labels_changed": 0, "source_csv_modified": False},
            "warnings": (["This export contains no Other rows; it does not establish when or how Other was excluded."]
                         if not any(c.casefold() == "other" for c in classes) else []) +
                        [f"Raw-axis selection and nominal {sampling_hz:g} Hz do not establish measured acquisition timing. The input profile does not alter the CSV.",
                         "Uniform within-second timestamps are an explicit approximation, not recovered or measured subsecond times. Variable bucket counts and retained overlapping annotations can affect weighting and uncertainty."]}


def _line_ranges(starts, ends):
    """Exact inclusive physical-line ranges, compacted only when adjacent."""
    ranges = []
    for start, end in zip(starts, ends):
        start, end = int(start), int(end)
        if ranges and start <= ranges[-1][1] + 1:
            ranges[-1][1] = max(ranges[-1][1], end)
        else:
            ranges.append([start, end])
    return ranges


def _physical_csv_lines(path, row_ids):
    """Map zero-based data records to physical lines without loading source rows.

    Unquoted single-line exports take a byte-count fast path. Quoted records,
    blank lines or multiline fields use csv.reader.line_num for exact ranges.
    """
    path = Path(path)
    ids = np.asarray(row_ids, dtype=np.int64)
    quoted, newlines, last = False, 0, b""
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            quoted = quoted or b'"' in chunk
            newlines += chunk.count(b"\n")
            last = chunk[-1:]
    physical_lines = newlines + int(bool(last) and last != b"\n")
    expected = int(ids.max()) + 1 if len(ids) else 0
    if not quoted and physical_lines == expected + 1:
        return ids + 2, ids + 2, {"physical_lines_verified": True,
            "method": "Unquoted source has exactly one header line plus one physical line per data record; verified by complete byte scan.",
            "source_data_records": expected, "source_physical_lines": physical_lines}
    _, delimiter, encoding = _csv_header(path)
    starts, ends, record = [], [], -1
    with path.open(newline="", encoding=encoding) as source:
        reader = csv.reader(source, delimiter=delimiter)
        next(reader, None)
        previous_end = reader.line_num
        for fields in reader:
            start, end = previous_end + 1, reader.line_num
            previous_end = end
            # Match pandas' normal skip_blank_lines behavior. A delimiter-only
            # row is a record and is not removed here.
            if not fields or (len(fields) == 1 and not fields[0].strip()):
                continue
            record += 1
            starts.append(start)
            ends.append(end)
    if len(ids) and int(ids.max()) >= len(starts):
        raise ValueError("Source CSV records do not match the reconstruction row IDs.")
    return np.asarray(starts, dtype=np.int64)[ids], np.asarray(ends, dtype=np.int64)[ids], {
        "physical_lines_verified": True, "method": "csv.reader.line_num, including quoted multiline records and skipped blank lines.",
        "source_data_records": len(starts), "source_physical_lines": physical_lines}


def _audit_csv(path, records, columns=None):
    table = records if isinstance(records, pd.DataFrame) else pd.DataFrame(records, columns=columns)
    table.to_csv(path, index=False, chunksize=50000)
    return {"filename": path.name, "label": path.name, "rows": len(table),
            "bytes": path.stat().st_size, "sha256": _sha(path)}


def _bounded_line_preview(records, keys):
    preview = []
    for record in records[:20]:
        item = {key: record[key] for key in keys}
        ranges = json.loads(item["source_csv_line_ranges"])
        item["source_csv_line_ranges"] = ranges[:20]
        item["source_csv_line_range_count"] = len(ranges)
        item["source_csv_line_ranges_truncated"] = len(ranges) > 20
        preview.append(item)
    return preview


def write_timestamp_reconstruction_audit(frame, output_dir, config, *, source_path=None) -> dict:
    """Write complete row/line provenance and bounded repetition summaries.

    ``frame`` is the canonical engine frame before label exclusions, with the
    original source fields retained. This function never changes that frame.
    Source rows and labels remain intact; repeat flags never become exclusions.
    Full row mappings are streamed to CSV; JSON contains only counts and bounded
    previews. Overlap disclosure is one record per bucket, avoiding a quadratic
    expansion into every possible pair of source blocks.
    """
    required = {"_row_id", "_animal", "_session", "_source_timestamp", "_source_second_ns",
                "_source_bucket", "_bucket_rank", "_bucket_count", "_timestamp", "_label",
                "acc_x", "acc_y", "acc_z"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError("Reconstruction audit is missing canonical fields: " + ", ".join(sorted(missing)))
    if frame["_row_id"].duplicated().any() or (frame["_row_id"] < 0).any():
        raise ValueError("Reconstruction source row IDs must be unique nonnegative data-record positions.")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    keep = [c for c in frame.columns if c in required or c in {"_source_animal", "_bookmark", "_source_line", "mag_x", "mag_y", "mag_z"}]
    work = frame[keep].sort_values("_row_id", kind="stable").reset_index(drop=True).copy()
    if "_source_animal" not in work:
        work["_source_animal"] = work["_animal"].astype(str)
    if "_bookmark" not in work:
        work["_bookmark"] = ""
    for name in ["_animal", "_session", "_source_animal", "_label", "_bookmark"]:
        work[name] = work[name].astype(str)
    line_info = {"physical_lines_verified": False,
                 "method": "Data-record position + 2; physical multiline layout was not available to verify.",
                 "source_data_records": None, "source_physical_lines": None}
    if source_path is not None:
        starts, ends, line_info = _physical_csv_lines(source_path, work["_row_id"].to_numpy())
        # Even a magnetometer-removal run should disclose repetition against all
        # supplied original axes. These loaded values are audit-only, never fed
        # into model feature construction.
        header, delimiter, encoding = _csv_header(source_path)
        mapping = config.get("columns", {})
        source_axis_names = dict(zip(["acc_x", "acc_y", "acc_z", "mag_x", "mag_y", "mag_z"], RAW_AXES))
        extras = {}
        for axis, original_name in source_axis_names.items():
            name = original_name if original_name in header else mapping.get(axis)
            if name in header and (axis not in work or mapping.get(axis) != name):
                extras[axis] = name
        bookmark_name = "Bookmark number" if "Bookmark number" in header else None
        needed = list(dict.fromkeys([*extras.values(), *([bookmark_name] if bookmark_name and work["_bookmark"].eq("").all() else [])]))
        if needed:
            source = pd.read_csv(source_path, sep=delimiter, encoding=encoding, usecols=needed,
                                 dtype=str, keep_default_na=False, na_filter=False)
            selected = source.iloc[work["_row_id"].to_numpy()]
            for axis, name in extras.items():
                work[axis] = pd.to_numeric(selected[name], errors="coerce").to_numpy()
            if bookmark_name in needed:
                work["_bookmark"] = selected[bookmark_name].astype(str).to_numpy()
    else:
        starts = work.get("_source_line", work["_row_id"] + 2).to_numpy(dtype=np.int64)
        ends = starts.copy()
    work["_line_start"], work["_line_end"] = starts, ends
    source_time = pd.to_datetime(work["_source_timestamp"], utc=True, errors="coerce")
    derived_time = pd.to_datetime(work["_timestamp"], utc=True, errors="coerce")
    if source_time.isna().any() or derived_time.isna().any():
        raise ValueError("The reconstruction audit requires valid original and derived timestamps.")
    work["_source_timestamp"] = source_time
    work["_timestamp"] = derived_time
    bucket_keys = ["_animal", "_session", "_source_second_ns"]
    groups = work.groupby(bucket_keys, sort=False, dropna=False)
    counts = groups["_row_id"].transform("size")
    ranks = groups.cumcount()
    if not counts.eq(work["_bucket_count"]).all() or not ranks.eq(work["_bucket_rank"]).all():
        raise ValueError("Audit input must contain every original bucket row in original source order, before exclusions.")
    policy = config.get("timestamp_policy", "exact")
    if policy == "uniform_within_second":
        if not source_time.eq(source_time.dt.floor("s")).all():
            raise ValueError("Uniform-within-second audit cannot overwrite measured fractional source times.")
        expected_offset_ns = ranks.to_numpy(dtype=np.int64) * 1_000_000_000 // counts.to_numpy(dtype=np.int64)
        expected_time = source_time + pd.to_timedelta(expected_offset_ns, unit="ns")
        if not derived_time.eq(expected_time).all():
            raise ValueError("Derived timestamps do not match the declared rank / actual bucket-count convention.")
    if groups["_source_bucket"].nunique().gt(1).any():
        raise ValueError("A displayed-second bucket has inconsistent audit identifiers.")
    raw_axes = [a for a in ["acc_x", "acc_y", "acc_z", "mag_x", "mag_y", "mag_z"] if a in work]
    block_change = work["_animal"].ne(work["_animal"].shift()) | work["_session"].ne(work["_session"].shift()) | work["_bookmark"].ne(work["_bookmark"].shift()) | work["_label"].ne(work["_label"].shift())
    work["_source_block"] = block_change.cumsum().astype(np.int64)
    repeat_keys = ["_animal", "_session", "_source_timestamp", *raw_axes]
    repeated = work.loc[work.duplicated(repeat_keys, keep=False)]
    repeated_rows = []
    raw_excess = raw_multilabel_rows = 0
    for number, (_, group) in enumerate(repeated.groupby(repeat_keys, sort=False, dropna=False), 1):
        labels = list(dict.fromkeys(group["_label"]))
        bookmarks = list(dict.fromkeys(group["_bookmark"]))
        block_ids = [int(v) for v in group["_source_block"].unique()]
        ranges = _line_ranges(group["_line_start"], group["_line_end"])
        raw_excess += len(group) - 1
        if len(labels) > 1:
            raw_multilabel_rows += len(group)
        first = group.iloc[0]
        repeated_rows.append({"repeat_group": f"raw-repeat-{number:06d}", "animal_id": first["_animal"],
            "session_id": first["_session"], "source_timestamp": str(first["_source_timestamp"]),
            "rows": len(group), "excess_over_one": len(group)-1,
            "source_csv_line_ranges": json.dumps(ranges, separators=(",", ":")),
            "source_csv_record_ids": json.dumps([int(x) for x in group["_row_id"]], separators=(",", ":")),
            "labels": json.dumps(labels, ensure_ascii=False), "bookmarks": json.dumps(bookmarks, ensure_ascii=False),
            "source_blocks": json.dumps(block_ids), "cross_label": len(labels)>1,
            "cross_bookmark": len(bookmarks)>1, "cross_source_block": len(block_ids)>1,
            **{axis: first[axis] for axis in raw_axes}})
    block_rows = []
    sequence_groups = defaultdict(list)
    for block_id, group in work.groupby("_source_block", sort=False):
        first = group.iloc[0]
        packed = np.empty(len(group), dtype=[("time", "<i8"), ("axes", "<f8", (len(raw_axes),))])
        packed["time"] = group["_source_timestamp"].astype("int64").to_numpy()
        packed["axes"] = group[raw_axes].to_numpy(dtype=float)
        sequence_sha = hashlib.sha256(packed.tobytes()).hexdigest()
        sequence_groups[(first["_animal"], first["_session"], len(group), sequence_sha)].append(int(block_id))
        block_rows.append({"source_block": int(block_id), "animal_id": first["_animal"],
            "source_animal_id": first["_source_animal"], "session_id": first["_session"],
            "bookmark": first["_bookmark"], "label": first["_label"], "rows": len(group),
            "first_source_record_id": int(group["_row_id"].iloc[0]), "last_source_record_id": int(group["_row_id"].iloc[-1]),
            "source_csv_line_ranges": json.dumps(_line_ranges(group["_line_start"], group["_line_end"]), separators=(",", ":")),
            "first_original_timestamp": str(group["_source_timestamp"].iloc[0]),
            "last_original_timestamp": str(group["_source_timestamp"].iloc[-1]),
            "minimum_original_timestamp": str(group["_source_timestamp"].min()),
            "maximum_original_timestamp": str(group["_source_timestamp"].max()),
            "raw_sensor_time_sequence_sha256": sequence_sha, "repeated_sequence_group": "",
            "repeated_sequence_group_size": 1})
    repeated_sequences = [ids for ids in sequence_groups.values() if len(ids)>1]
    block_lookup = {row["source_block"]: row for row in block_rows}
    for number, ids in enumerate(repeated_sequences, 1):
        for identifier in ids:
            block_lookup[identifier]["repeated_sequence_group"] = f"source-sequence-{number:06d}"
            block_lookup[identifier]["repeated_sequence_group_size"] = len(ids)
    block_counts = work.groupby(bucket_keys, sort=False)["_source_block"].transform("nunique")
    overlaps = work.loc[block_counts>1]
    overlap_rows = []
    for _, group in overlaps.groupby(bucket_keys, sort=False):
        first = group.iloc[0]
        parts = []
        for block_id, subset in group.groupby("_source_block", sort=False):
            parts.append({"source_block": int(block_id), "label": str(subset["_label"].iloc[0]),
                          "bookmark": str(subset["_bookmark"].iloc[0]), "rows": len(subset),
                          "source_csv_line_ranges": _line_ranges(subset["_line_start"], subset["_line_end"])})
        overlap_rows.append({"source_bucket": first["_source_bucket"], "animal_id": first["_animal"],
            "session_id": first["_session"], "original_displayed_second": str(first["_source_timestamp"].floor("s")),
            "rows": len(group), "source_block_count": len(parts), "label_count": int(group["_label"].nunique()),
            "bookmark_count": int(group["_bookmark"].nunique()),
            "cross_label": group["_label"].nunique()>1,
            "source_csv_line_ranges": json.dumps(_line_ranges(group["_line_start"], group["_line_end"]), separators=(",", ":")),
            "source_blocks_and_exact_line_ranges": json.dumps(parts, ensure_ascii=False, separators=(",", ":"))})
    row_audit = pd.DataFrame({"source_record_id": work["_row_id"], "source_csv_line_start": work["_line_start"],
        "source_csv_line_end": work["_line_end"], "source_animal_id": work["_source_animal"],
        "animal_id": work["_animal"], "session_id": work["_session"], "label": work["_label"],
        "bookmark": work["_bookmark"], "source_block": work["_source_block"],
        "original_timestamp": source_time.astype(str), "source_bucket": work["_source_bucket"],
        "bucket_original_order_rank": ranks, "bucket_actual_row_count": counts,
        "assigned_offset_nanoseconds": derived_time.astype("int64")-source_time.astype("int64"),
        "derived_timestamp": derived_time.astype(str)})
    files = [_audit_csv(out/"timestamp_row_audit.csv", row_audit)]
    files.append(_audit_csv(out/"repeated_sensor_rows.csv", repeated_rows,
        ["repeat_group", "animal_id", "session_id", "source_timestamp", "rows", "excess_over_one", "source_csv_line_ranges",
         "source_csv_record_ids", "labels", "bookmarks", "source_blocks", "cross_label", "cross_bookmark", "cross_source_block", *raw_axes]))
    files.append(_audit_csv(out/"source_blocks.csv", block_rows,
        ["source_block", "animal_id", "source_animal_id", "session_id", "bookmark", "label", "rows", "first_source_record_id",
         "last_source_record_id", "source_csv_line_ranges", "first_original_timestamp", "last_original_timestamp",
         "minimum_original_timestamp", "maximum_original_timestamp", "raw_sensor_time_sequence_sha256",
         "repeated_sequence_group", "repeated_sequence_group_size"]))
    files.append(_audit_csv(out/"overlapping_source_blocks.csv", overlap_rows,
        ["source_bucket", "animal_id", "session_id", "original_displayed_second", "rows", "source_block_count",
         "label_count", "bookmark_count", "cross_label", "source_csv_line_ranges", "source_blocks_and_exact_line_ranges"]))
    nominal_hz = float(config.get("sampling_hz", 10.0))
    bucket_sizes = groups.size()
    histogram = {str(int(k)): int(v) for k,v in bucket_sizes.value_counts().sort_index().items()}
    summary = {"schema_version": 2, "policy": policy, "approximate_timestamps": policy == "uniform_within_second",
        "source_csv_name": Path(source_path).name if source_path is not None else None,
        "source_csv_sha256": _sha(source_path) if source_path is not None else None,
        "source_csv_modified": False, "source_rows": len(work), "retained_rows": len(work),
        "dropped_rows": 0, "deduplicated_rows": 0, "labels_changed": 0,
        "timestamp_rows_with_nonzero_assigned_offset": int(derived_time.ne(source_time).sum()),
        "buckets": len(bucket_sizes), "bucket_row_count_histogram": histogram,
        "configured_sampling_hz": nominal_hz, "measured_native_frequency_verified": False,
        "animal_count": int(work["_animal"].nunique()), "real_session_count": int(work[["_animal","_session"]].drop_duplicates().shape[0]),
        "formula": ("derived timestamp = original displayed whole second + floor(original CSV-order rank * 1,000,000,000 / actual bucket row count) nanoseconds; group by animal + true session + displayed second; rank starts at 0"
                    if policy == "uniform_within_second" else "source timestamp + original-order rank / configured sampling_hz" if policy == "ordered_samples_within_second"
                    else "Source timestamps are preserved unchanged; no fractional times are allocated."),
        "numeric_convention": ("Integer floor to nanosecond resolution, identical at import and model preparation; this is an approximation, not measured timing precision."
                               if policy == "uniform_within_second" else "Original source precision is retained unless the separately selected strict reconstruction policy applies."),
        "denominator_is_actual_bucket_count": policy == "uniform_within_second",
        "configured_hz_used_as_reconstruction_denominator": policy == "ordered_samples_within_second",
        "ordering": "Row audit stays in original CSV order. Model processing may use stable chronological order afterward; source row IDs remain unchanged.",
        "line_numbering": {"source_record_id": "Zero-based data-record position, excluding header.",
                           "source_csv_lines": "One-based inclusive physical line numbers; header is normally line 1. Exact ranges include multiline field records.", **line_info},
        "repeat_detection_axes": raw_axes, "repeat_key": ["animal_id", "real_session", "original_timestamp", *raw_axes],
        "repeated_raw_key_groups": len(repeated_rows), "rows_in_repeated_raw_key_groups": len(repeated),
        "excess_rows_over_one_per_repeated_key": raw_excess,
        "repeated_raw_key_groups_cross_label": sum(row["cross_label"] for row in repeated_rows),
        "rows_in_cross_label_repeated_raw_groups": raw_multilabel_rows,
        "repeated_raw_key_groups_cross_bookmark": sum(row["cross_bookmark"] for row in repeated_rows),
        "source_blocks": len(block_rows), "overlapping_source_block_buckets": len(overlap_rows),
        "overlapping_buckets_cross_label": sum(row["cross_label"] for row in overlap_rows),
        "exact_repeated_source_sequence_groups": len(repeated_sequences),
        "blocks_in_exact_repeated_source_sequences": sum(len(ids) for ids in repeated_sequences),
        "source_block_definition": "Contiguous original-CSV run of the same animal, true session, bookmark and label. Annotation blocks are metadata, not independent biological bouts or physical sessions.",
        "sequence_hash_definition": "Original timestamp nanoseconds and audit axes as little-endian int64 + float64, in source row order; labels/bookmarks excluded. Grouping remains within the same animal and true session.",
        "retention_policy": "Keep every repeated/overlapping source row and its existing label. Flags never exclude, deduplicate, relabel, or force a different train/test/validation assignment.",
        "limitations": [
            "Uniformly assigned fractional times are an explicit approximation, not recovered subsecond measurements or evidence of measured 10 Hz acquisition.",
            "Buckets with different row counts have different assigned spacings. Under this policy, feature windows and static means use reconstructed elapsed time with variable row counts. Savitzky-Golay smoothing remains sample-index based, so its physical duration varies; target_hz controls row thinning and is not a measured acquisition rate.",
            "Overlapping annotations and repeated sensor values remain in the data and can change weighting. Their retention does not create independent biological observations or resolve label conflicts.",
            "Identical quantized sensor values do not alone prove duplicate physical samples; the audit flags matching source keys without deleting them.",
            "All source rows are retained at import/reconstruction. Ordinary grouped splitting, embargo, feature-support and transition-window rules still determine evaluated windows and are reported separately.",
            "Bookmark identifiers never define reconstruction buckets or substitute for verified physical sessions."
        ],
        "preview_limit": 20, "line_ranges_per_preview_limit": 20,
        "repeated_key_preview": _bounded_line_preview(repeated_rows, ["repeat_group","animal_id","rows","cross_label","source_csv_line_ranges"]),
        "overlap_preview": _bounded_line_preview(overlap_rows, ["source_bucket","animal_id","rows","source_block_count","cross_label","source_csv_line_ranges"]),
        "files": list(files)}
    summary_path = out/"timestamp_reconstruction_audit.json"
    encoded = json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False,
                         default=lambda v: v.item() if hasattr(v,"item") else str(v))
    summary_path.write_text(encoded+"\n", encoding="utf-8")
    # The caller may immediately send the return value through FastAPI's JSON
    # encoder. Keep it byte-equivalent in meaning to the on-disk JSON, with no
    # NumPy scalar or pandas timestamp objects escaping through previews.
    summary = json.loads(encoded)
    files.append({"filename": summary_path.name, "label": "Timestamp reconstruction and retained-repetition audit", "rows": None,
                  "bytes": summary_path.stat().st_size, "sha256": _sha(summary_path)})
    return {"files": files, "summary": summary}


def write_source_audit(csv_path, output_dir, profile=None) -> dict:
    """Prepare the chosen derived timeline and audit it before any model fit.

    The CSV itself is never written. The same canonical audit function is used
    by the engine, so import-time disclosure and run-time evidence use one rule.
    """
    profile = profile if profile is not None else profile_csv(csv_path)
    if not profile.get("recognized"):
        return {"files": [], "summary": {"recognized": False, "source_csv_modified": False}}
    config = profile.get("config") or profile["suggested_config"]
    columns = config["columns"]
    header, delimiter, encoding = _csv_header(csv_path)
    names = list(dict.fromkeys([value for value in columns.values() if value in header] +
                              (["Bookmark number"] if "Bookmark number" in header else [])))
    raw = pd.read_csv(csv_path, sep=delimiter, encoding=encoding, usecols=names,
                      dtype=str, keep_default_na=False, na_filter=False)
    if not profile.get("readiness", {}).get("can_run", False):
        raise ValueError("The source profile has structural/timing errors under its selected policy; inspect its readiness reasons before producing a derived timeline.")
    source_id = raw[columns["animal_id"]].astype(str)
    parsed_id = source_id.str.extract(IDENTITY.pattern)
    animal = parsed_id["animal_id"] if config.get("animal_id_policy") == "logger_individual_suffix" else source_id
    session = raw[columns["session"]].astype(str) if columns.get("session") else pd.Series("recording",index=raw.index)
    if config.get("animal_id_policy") == "logger_individual_suffix":
        session = session + "|logger:" + parsed_id["logger_id"]
    stamp = raw[columns["timestamp"]] if columns.get("timestamp") else raw[columns["date"]] + " " + raw[columns["time"]]
    original_time = pd.to_datetime(stamp, format=config.get("timestamp_format") or "mixed", dayfirst=True, utc=True, errors="coerce")
    frame = pd.DataFrame({"_row_id": np.arange(len(raw),dtype=np.int64), "_animal": animal,
                          "_source_animal": source_id, "_session": session, "_source_timestamp": original_time,
                          "_source_second_ns": original_time.dt.floor("s").astype("int64"), "_label": raw[columns["label"]].astype(str),
                          "_bookmark": raw["Bookmark number"].astype(str) if "Bookmark number" in raw else ""})
    group = frame.groupby(["_animal","_session","_source_second_ns"],sort=False)
    frame["_source_bucket"] = group.ngroup()
    frame["_bucket_rank"] = group.cumcount()
    frame["_bucket_count"] = group["_row_id"].transform("size")
    if config.get("timestamp_policy") == "uniform_within_second":
        offset_ns = frame["_bucket_rank"].to_numpy(dtype=np.int64) * 1_000_000_000 // frame["_bucket_count"].to_numpy(dtype=np.int64)
        frame["_timestamp"] = original_time + pd.to_timedelta(offset_ns, unit="ns")
    elif config.get("timestamp_policy") == "ordered_samples_within_second":
        frame["_timestamp"] = original_time + pd.to_timedelta(frame["_bucket_rank"] / config["sampling_hz"], unit="s")
    else:
        frame["_timestamp"] = original_time
    for axis in ["acc_x","acc_y","acc_z","mag_x","mag_y","mag_z"]:
        if columns.get(axis) in raw:
            frame[axis] = pd.to_numeric(raw[columns[axis]], errors="coerce")
    return write_timestamp_reconstruction_audit(frame, output_dir, config, source_path=csv_path)
