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

MAX_ROWS = 50_000_000
MAX_RANGES = 2_048
ID = re.compile("[a-f0-9]{32}")


def selections(folder, ranges):
    """Validate 1-based inclusive source row ranges before loading any tables."""
    if not 1 <= len(ranges) <= MAX_RANGES:
        raise ValueError(f"Select 1–{MAX_RANGES:,} recording ranges.")
    seen, result, total = {}, [], 0
    for entry in ranges:
        key = entry["source"]
        if not ID.fullmatch(key):
            raise ValueError("Invalid recording reference.")
        info = read_json(folder / key / "source.json")
        if not info:
            raise ValueError("A selected recording is unavailable. Import the source again.")
        start, stop = entry["first"], entry.get("last") or info["source_rows"]
        if not (1 <= start <= stop <= info["source_rows"]):
            raise ValueError(f"{info['name']} has rows 1 to {info['source_rows']}. Check the selected range.")
        start_abs = info["source_start"] + start
        stop_abs = info["source_start"] + stop
        previous = seen.setdefault(info["sha256"], [])
        if any(right >= start_abs and left <= stop_abs for left, right in previous):
            raise ValueError("Two ranges overlap in the same recording. Keep each sample in one animal only.")
        previous.append((start_abs, stop_abs))
        total += int((stop - start + 1) * info["rows"] / info["source_rows"])
        result.append({**entry, "last": stop, "input": info})
    if total > MAX_ROWS:
        raise ValueError(f"{total:,} rows selected. Split into runs of at most {MAX_ROWS:,} rows.")
    expected = total * 200 + 256 * 1024**2
    if shutil.disk_usage(folder).free < expected:
        raise ValueError(f"Allow about {expected/1e9:.2f} GB of disk for the combined exports. "
                         "Free space or use a smaller selection.")
    if max(item["input"]["rows"] for item in result) * 900 > psutil.virtual_memory().available * .6:
        raise ValueError("Limited free RAM for a recording part. Close other applications and retry.")
    return result


def frames(folder, ranges, log):
    """Recompute each partial range directly from its original rows. Never join context across ranges, files or clock resets."""
    from .recordings import load_recording
    total = 0
    verified = set()
    for index, item in enumerate(ranges, 1):
        info = item["input"]
        path = folder / item["source"] / "samples.parquet"
        try:
            if path not in verified:
                if digest(path) != info["table_sha256"]:
                    raise ValueError("A prepared table has changed. Re-import its source.")
                verified.add(path)
            if item["first"] == 1 and item["last"] == info["source_rows"]:
                frame = pd.read_parquet(path)
                audit = {k: info[k] for k in ("rate_hz", "median_hz", "sampling", "resampled_sessions",
                                             "source_rows", "rows", "start", "end", "warnings")}
            else:
                # Split *before* interpolation, smoothing or anti-alias filtering.
                raw = next(path.parent.glob("upload.*"))
                if digest(raw) != info.get("raw_sha256", info["sha256"]):
                    raise ValueError("The original recording has changed. Import it again.")
                frame, audit = load_recording(raw, rate_hz=info["declared_rate"],
                    start_row=info.get("local_start", info["source_start"]) + item["first"] - 1,
                    stop_row=info.get("local_start", info["source_start"]) + item["last"],
                    source_offset=info.get("raw_offset", 0),
                    paper_codes=info["study_codes"], thumb=info["thumb"])
                if info.get("needs_id"):
                    frame["animal_id"] = info["animals"][0]
                for note in audit["warnings"]:
                    log(note)
            total += len(frame)
            if total > MAX_ROWS:
                raise ValueError(f"Over {MAX_ROWS:,} prepared samples. Split into smaller jobs.")
            if item["animal"].strip():
                if frame.animal_id.nunique() > 1:
                    raise ValueError("A range contains multiple recorded animals. Keep source IDs or split by animal.")
                frame["animal_id"] = item["animal"].strip()
            frame["session"] = f"{index}/" + frame.session.astype(str)
            item["applied"] = {**audit, "animals": frame.animal_id.unique().tolist(),
                               "session_prefix": f"{index}/", "sessions": frame.session.nunique()}
            log(f"{item['input']['name']} · rows {item['first']}–{item['last']} · "
                f"{frame.animal_id.nunique()} animal(s) · {frame.session.nunique()} session(s)")
            frame.attrs["source"] = {**info, "full_part": item["first"] == 1 and item["last"] == info["source_rows"]}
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
        stream = sections(frames(base / "sources", config["ranges"], log), log)
        result = run_field(stream, out, job=job, model_dir=model, log=log, **opts)
        write_json(out / "provenance.json", config)
        result["files"] = sorted(p.name for p in out.iterdir() if p.is_file() and not p.name.startswith("."))
        write_json(job / "result.json", result)
        log(f"Completed {result['windows']:,} windows · {result['device']}")
        status("completed", windows=result["windows"], device=result["device"],
               batches=result["batches"], rows=result["rows"], skipped=len(result["skipped"]))
    except Exception as error:
        traceback.print_exc()
        status("failed", error=str(error) or type(error).__name__)


if __name__ == "__main__":
    execute(Path(sys.argv[1]))
