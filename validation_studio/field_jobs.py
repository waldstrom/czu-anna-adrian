"""Run one desktop analysis in its own process, with a durable input and event log."""
from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import sys
import traceback

import numpy as np
import pandas as pd
import psutil

from .runtime import digest, now, read_json, write_json
from .study_models import MODEL_IDS, ROOT as MODELS

# Training retains a joint table of labelled feature windows. Inference
# streams sections and writes results incrementally, regardless of duration.
MAX_ROWS = 50_000_000
# A batch may contain many split files, but each worker still handles at
# most one job's worth of ranges at a time.
MAX_RANGES = 2_048
MAX_BATCH_RANGES = 65_536
ID = re.compile("[a-f0-9]{32}")


def _selected_clock(directory, info, first, last):
    """Keep sample offsets and genuine breaks within a 1-based inclusive selection."""
    from .field_timeline import read_clock
    times, breaks = read_clock(directory, info)
    offset = first - 1
    return times[offset:last], breaks[(breaks > offset) & (breaks < last)] - offset, info["median_hz"]


def selections(folder, ranges, *, inference=False):
    """Validate 1-based inclusive source row ranges before loading any tables."""
    if not 1 <= len(ranges) <= MAX_RANGES:
        raise ValueError(f"Select 1–{MAX_RANGES:,} recording ranges.")
    seen, origins, result, total, peak = {}, {}, [], 0, 0
    for entry in ranges:
        key = entry["source"]
        if not ID.fullmatch(key):
            raise ValueError("Invalid recording reference.")
        info = read_json(folder / key / "source.json")
        if not info:
            raise ValueError("A selected recording is unavailable. Import the source again.")
        if info.get("deferred") and not inference:
            raise ValueError(f"{info['name']} was indexed for inference only. "
                             "Import the recording with full preparation for training or fine-tuning.")
        start, stop = entry["first"], entry.get("last") or info["source_rows"]
        if not (1 <= start <= stop <= info["source_rows"]):
            raise ValueError(f"{info['name']} has rows 1 to {info['source_rows']}. Check the selected range.")
        start_abs = info["source_start"] + start
        stop_abs = info["source_start"] + stop
        previous = seen.setdefault(info["sha256"], [])
        # A browser slice hashes only the transferred bytes. Match the
        # original name and size too when one of the inputs is a slice.
        # Only two slices can also be distinguished by modification time.
        part = info.get("file_slice")
        related = origins.setdefault((info["name"], info.get("original_bytes")), [])
        if (any(right >= start_abs and left <= stop_abs for left, right in previous)
                or any(right >= start_abs and left <= stop_abs and (part or other)
                       and (not part or not other or part["modified_ms"] == other["modified_ms"])
                       for left, right, other in related)):
            raise ValueError("Two ranges overlap in the same recording. Keep each sample in one animal only.")
        previous.append((start_abs, stop_abs))
        related.append((start_abs, stop_abs, part))
        raw_rows = stop - start + 1
        if info.get("deferred"):
            # Check the actual requested slice. Parts may contain sessions
            # at very different rates, including ones that need upsampling.
            prepared = info["rows"]
            if raw_rows < info["source_rows"]:
                from .recordings import _grid_shape
                times, breaks, _ = _selected_clock(folder / key, info, start, stop)
                _, _, counts = _grid_shape(times, np.r_[0, breaks, raw_rows])
                prepared = int(counts.sum())
            total += prepared
            peak = max(peak, raw_rows * 1400, prepared * 900)
        else:
            total += int(raw_rows * info["rows"] / info["source_rows"])
            peak = max(peak, info["rows"] * 900)
        result.append({**entry, "last": stop, "input": info})
    if not inference and total > MAX_ROWS:
        raise ValueError(f"{total:,} rows selected. Select at most {MAX_ROWS:,} prepared samples "
                         "for training, keeping each animal's data together.")
    # Reserve space for indexed predictions, sensor traces and matched labels
    # alongside the original feature and prediction tables.
    expected = total * 300 + 256 * 1024**2
    if shutil.disk_usage(folder).free < expected:
        raise ValueError(f"Allow about {expected/1e9:.2f} GB of disk for the combined exports. "
                         "Free space or use a smaller selection.")
    if peak > psutil.virtual_memory().available * .6:
        raise ValueError("Limited free RAM for a recording part. Close other applications and retry.")
    return result


def frames(folder, ranges, log, training_labels=None, *, inference=False, on_part=None):
    """Recompute each partial range directly from its original rows. Never join context across ranges, files or clock resets."""
    from .recordings import load_recording
    total = 0
    verified = set()
    for index, item in enumerate(ranges, 1):
        info = item["input"]
        deferred = info.get("deferred", False)
        if on_part:
            on_part(index, info["name"])
        path = folder / item["source"] / "samples.parquet"
        try:
            if deferred:
                if not inference:
                    raise ValueError("Import the recording with full preparation for training or fine-tuning.")
                if not info.get("clock_sha256"):
                    raise ValueError("Missing clock index. Import the recording again.")
                log(f"{info['name']} · preparing sensor data for range {index:,}/{len(ranges):,} · "
                    f"{item['last'] - item['first'] + 1:,} source rows")
            elif path not in verified:
                if digest(path) != info["table_sha256"]:
                    raise ValueError("A prepared table has changed. Re-import its source.")
                verified.add(path)
            if not deferred and item["first"] == 1 and item["last"] == info["source_rows"]:
                frame = pd.read_parquet(path)
                audit = {k: info[k] for k in ("rate_hz", "median_hz", "sampling", "resampled_sessions",
                                             "source_rows", "rows", "start", "end", "warnings")}
            else:
                # Split *before* interpolation, smoothing or anti-alias filtering.
                raw = next(path.parent.glob("upload.*"))
                if raw.is_symlink() or digest(raw) != info.get("raw_sha256", info["sha256"]):
                    raise ValueError("The original recording has changed. Import it again.")
                clock = None
                if info.get("clock_sha256"):
                    clock = _selected_clock(path.parent, info, item["first"], item["last"])
                frame, audit = load_recording(raw, rate_hz=info["declared_rate"],
                    start_row=info.get("local_start", info["source_start"]) + item["first"] - 1,
                    stop_row=info.get("local_start", info["source_start"]) + item["last"],
                    source_offset=info.get("raw_offset", 0), indexed_clock=clock,
                    event_used=info.get("event_used"),
                    paper_codes=info["study_codes"], thumb=info["thumb"])
                if info.get("needs_id"):
                    frame["animal_id"] = info["animals"][0]
                for note in audit["warnings"]:
                    log(note)
            total += len(frame)
            if not inference and total > MAX_ROWS:
                raise ValueError(f"Over {MAX_ROWS:,} prepared samples. Select shorter training ranges.")
            if item["animal"].strip():
                if frame.animal_id.nunique() > 1:
                    raise ValueError("A range contains multiple recorded animals. Keep source IDs or split by animal.")
                frame["animal_id"] = item["animal"].strip()
            frame["session"] = f"{index}/" + frame.session.astype(str)
            if training_labels is not None:
                training_labels.label_samples(frame)
            item["applied"] = {**audit, "animals": frame.animal_id.unique().tolist(),
                               "session_prefix": f"{index}/", "sessions": frame.session.nunique()}
            start = info["source_start"] + item["first"]
            end = info["source_start"] + item["last"]
            log(f"{info['name']} · range {index:,}/{len(ranges):,} · source rows {start:,}–{end:,} · "
                f"{total:,} prepared samples read · "
                f"{frame.animal_id.nunique()} animal(s) · {frame.session.nunique()} session(s)")
            frame.attrs["source"] = {**info, "starts_part": item["first"] == 1,
                                     "ends_part": item["last"] == info["source_rows"]}
            yield frame
            del frame
        except (ValueError, OSError, StopIteration) as exc:
            detail = str(exc) or "Input unavailable. Import it again."
            raise ValueError(f"{info['name']} · range {index}. {detail}") from exc


def trace(frame):
    """Small browser preview. Display the first continuous segment, never bridge gaps."""
    first = frame.iloc[0]
    mask = frame.session.eq(first.session) & frame.animal_id.eq(first.animal_id)
    segment = frame[mask]
    return _trace(sample_trace(segment), partial=len(frame) > len(segment))


def sample_trace(segment):
    # Select real observations at the VeDBA maxima and minima of small bins
    # to preserve short movement bursts in long-recording previews.
    stride = max(1, (len(segment) + 899) // 900)
    positions = np.arange(len(segment))
    if stride > 1:
        values = segment.vedba.to_numpy()
        bins = np.pad(values, (0, -len(segment) % stride), mode="edge").reshape(-1, stride)
        starts = np.arange(0, len(segment), stride)
        positions = np.unique(np.r_[0, starts + bins.argmax(1), starts + bins.argmin(1), len(segment)-1])
    return segment.iloc[positions].copy()


def _trace(segment, partial):
    first = segment.iloc[0]
    channels = ["acc_x", "acc_y", "acc_z", "vedba"]
    elapsed = (segment.timestamp - first.timestamp).dt.total_seconds()
    return {"id": str(first.animal_id), "session": str(first.session),
            "start": first.timestamp.isoformat(), "seconds": round(elapsed.iloc[-1] + .1, 6),
            "offsets": elapsed.round(6).tolist(), "partial": partial,
            "samples": segment[channels].round(5).to_numpy().tolist()}


def reference_overlap(job, config):
    """Look for reused source files and IDs, including parents of continued fits."""
    digests, animals, seen = set(), set(), set()
    model = config["model"]
    while model and ID.fullmatch(model) and model not in seen:
        seen.add(model)
        parent = read_json(job.parent / model / "outputs/provenance.json", {})
        for part in parent.get("ranges", []):
            digests.add(part["input"]["sha256"])
            animals.update(part.get("applied", {}).get("animals", []))
        model = parent.get("model")
    if model in MODEL_IDS:
        data = read_json(MODELS.parent / "example_data/recordings.json", {}).get("animals", {})
        animals.update(data)
        digests.update(r["sha256"] for d in data.values() for r in d["recordings"])
    selected = {a for part in config["ranges"] for a in part["applied"]["animals"]}
    repeated = {part["input"]["sha256"] for part in config["ranges"]} & digests
    return {"shared_sources": len(repeated), "shared_ids": sorted(selected & animals)}


def execute(job):
    from .field_engine import run_field
    config = read_json(job / "request.json")
    base = job.parent.parent
    out = job / "outputs"
    out.mkdir()

    def log(message):
        print(now(), message, flush=True)

    def status(state, **extras):
        write_json(job / "status.json", {**read_json(job / "status.json"),
                                        "status": state, "updated": now(), **extras})
    try:
        status("running", pid=os.getpid())
        opts = config["options"]
        model = config["model"]
        if model and model not in MODEL_IDS:
            if not ID.fullmatch(model):
                raise ValueError("Invalid model ID.")
            model = job.parent / model / "outputs"
        if model:
            location = MODELS / model if isinstance(model, str) else model
            config["model_sha256"] = digest(location / "model.ubj")
            config["model_metadata_sha256"] = digest(location / "model.json")
            if isinstance(model, str):
                config["training_input_sha256"] = read_json(location / "model.json")["input_sha256"]
        from .field_batches import sections
        annotations = None
        if config.get("labels"):
            from .field_labels import Intervals, read_intervals
            source = base / "labels" / config["labels"]["id"] / "labels.csv"
            if not source.is_file() or digest(source) != config["labels"]["sha256"]:
                raise ValueError("Label CSV unavailable or changed. Attach the original CSV again.")
            annotations = Intervals(read_intervals(source.read_bytes()))
            shutil.copyfile(source, out / "labels.csv")
            log(f"Using {config['labels']['name']} instead of embedded labels")
        inference = opts["mode"] == "inference"
        def part_started(index, name):
            status("running", block=index, recording=name)

        inputs = frames(base / "sources", config["ranges"], log, None if inference else annotations,
                        inference=inference, on_part=part_started if inference else None)
        stream = sections(inputs, log, live=inference, training_labels=None if inference else annotations)
        result = run_field(stream, out, job=job, model_dir=model, log=log, annotations=annotations, **opts)
        if inference:
            overlap = reference_overlap(job, config)
            result["training_overlap"] = config["training_overlap"] = overlap
            if overlap["shared_sources"] or overlap["shared_ids"]:
                log(f"Training data check · {overlap['shared_sources']} shared source files · "
                    f"{len(overlap['shared_ids'])} shared animal IDs. Check independence before reporting scores.")
        write_json(out / "provenance.json", config)
        result["files"] = sorted(p.name for p in out.iterdir() if p.is_file() and not p.name.startswith("."))
        write_json(job / "result.json", result)
        log(f"Completed {result['windows']:,} windows · {result['device']}")
        status("completed", windows=result["windows"], device=result["device"],
               matched=result.get("comparison", {}).get("matched", 0),
               batches=result["batches"], rows=result["rows"], skipped=len(result["skipped"]))
    except Exception as error:
        traceback.print_exc()
        status("failed", error=str(error) or type(error).__name__)


if __name__ == "__main__":
    execute(Path(sys.argv[1]))
