"""Run one desktop analysis in its own process, with a durable input and event log."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys
import traceback

import numpy as np
import pandas as pd
import psutil

from .runtime import digest, now, read_json, write_json
from .study_models import MODEL_IDS, ROOT as MODELS

MAX_ROWS = 2_000_000
ID = re.compile("[a-f0-9]{32}")


def selections(folder, ranges):
    """Validate 1-based inclusive source row ranges before loading any tables."""
    if not 1 <= len(ranges) <= 128:
        raise ValueError("Select 1–128 recording ranges.")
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
    if total * 1400 > psutil.virtual_memory().available * .6:
        raise ValueError("Limited free RAM. Close other applications or select fewer rows per run.")
    return result


def frames(folder, ranges, log):
    """Recompute each partial range directly from its original rows. Never join context across ranges, files or clock resets."""
    from .recordings import load_recording
    total = 0
    by_source = {}
    for index, item in enumerate(ranges, 1):
        by_source.setdefault(item["source"], []).append((index, item))
    for source, entries in by_source.items():
        path = folder / source / "samples.parquet"
        if digest(path) != entries[0][1]["input"]["table_sha256"]:
            raise ValueError("A prepared table has changed. Re-import its source.")
        for index, item in entries:
            info = item["input"]
            if item["first"] == 1 and item["last"] == info["source_rows"]:
                frame = pd.read_parquet(path)
                audit = {k: info[k] for k in ("rate_hz", "median_hz", "sampling", "resampled_sessions",
                                             "source_rows", "rows", "start", "end", "warnings")}
            else:
                # Split *before* interpolation, smoothing or anti-alias filtering.
                raw = next(path.parent.glob("upload.*"))
                if digest(raw) != info["sha256"]:
                    raise ValueError("The original recording has changed. Import it again.")
                frame, audit = load_recording(raw, rate_hz=info["declared_rate"],
                    start_row=info["source_start"] + item["first"] - 1,
                    stop_row=info["source_start"] + item["last"],
                    paper_codes=info["study_codes"], thumb=info["thumb"])
                if info.get("needs_id"):
                    frame["animal_id"] = info["animals"][0]
                for note in audit["warnings"]:
                    log(note)
            total += len(frame)
            if total > MAX_ROWS:
                raise ValueError("Over two million prepared samples. Shorten the selected ranges.")
            if item["animal"].strip():
                if frame.animal_id.nunique() > 1:
                    raise ValueError("A range contains multiple recorded animals. Keep source IDs or split by animal.")
                frame["animal_id"] = item["animal"].strip()
            frame["session"] = f"{index}/" + frame.session.astype(str)
            item["applied"] = {**audit, "animals": frame.animal_id.unique().tolist(),
                               "session_prefix": f"{index}/", "sessions": frame.session.nunique()}
            log(f"{item['input']['name']} · rows {item['first']}–{item['last']} · "
                f"{frame.animal_id.nunique()} animal(s) · {frame.session.nunique()} session(s)")
            yield frame


def trace(frame):
    """Small browser preview. Display the first continuous segment, never bridge gaps."""
    first = frame.iloc[0]
    mask = frame.session.eq(first.session) & frame.animal_id.eq(first.animal_id)
    segment = frame[mask]
    # Select real observations at the VeDBA maxima and minima of small bins
    # to preserve short movement bursts in long-recording previews.
    stride = max(1, (len(segment) + 899) // 900)
    positions = np.arange(len(segment))
    if stride > 1:
        values = segment.vedba.to_numpy()
        bins = np.pad(values, (0, -len(segment) % stride), mode="edge").reshape(-1, stride)
        starts = np.arange(0, len(segment), stride)
        positions = np.unique(np.r_[0, starts + bins.argmax(1), starts + bins.argmin(1), len(segment)-1])
    channels = ["acc_x", "acc_y", "acc_z", "vedba"]
    elapsed = (segment.timestamp - first.timestamp).dt.total_seconds()
    return {"id": str(first.animal_id), "session": str(first.session),
            "start": first.timestamp.isoformat(), "seconds": round(elapsed.iloc[-1] + .1, 6),
            "offsets": elapsed.iloc[positions].round(6).tolist(), "partial": len(frame) > len(segment),
            "samples": segment[channels].iloc[positions].round(5).to_numpy().tolist()}


def session_results(frame, job, out, result):
    """Write per-animal time budgets and bounded previews for multi-recording inference."""
    bouts = pd.read_csv(out / "bouts.csv", keep_default_na=False,
                        dtype={"animal_id": str, "session": str, "label": str})
    budgets = bouts.groupby(["animal_id", "label"], as_index=False).agg(
        seconds=("seconds", "sum"), bouts=("seconds", "size"))
    budgets["fraction"] = budgets.seconds / budgets.groupby("animal_id").seconds.transform("sum")
    budgets.to_csv(out / "time_budgets.csv", index=False)
    if result["mode"] != "inference":
        return
    segments = frame.groupby(["animal_id", "session"], sort=False)
    groups = bouts.groupby(["animal_id", "session"], sort=False)
    if len(segments) == 1:
        return
    # Store many session previews in a single, indexed local file. Client
    # requests identify sessions only by position in the verified run.
    result["sessions"] = []
    offsets = []
    with (job / "sessions.jsonl").open("wb") as stream:
        for key, segment in segments:
            if key not in groups.indices:
                continue
            group = groups.get_group(key)
            counts = group.groupby("label").seconds.sum().to_dict()
            item = {"trace": trace(segment), "counts": counts, "windows": sum(counts.values()),
                    "bouts": group.head(300).to_dict("records"), "bout_count": len(group)}
            result["sessions"].append({"animal": key[0], "session": key[1], "windows": item["windows"]})
            offsets.append(stream.tell())
            stream.write((json.dumps(item, allow_nan=False, separators=(",", ":")) + "\n").encode())
    write_json(job / "offsets.json", offsets)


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
        frame = pd.concat(frames(base / "sources", config["ranges"], log), ignore_index=True)
        log(f"Prepared {len(frame):,} samples. Computing features within each session.")
        write_json(out / "trace.json", trace(frame))
        result = run_field(frame, out, model_dir=model, log=log, **opts)
        if result["bout_count"]:
            session_results(frame, job, out, result)
        write_json(out / "provenance.json", config)
        result["files"] = sorted(p.name for p in out.iterdir() if p.is_file() and not p.name.startswith("."))
        write_json(job / "result.json", result)
        log(f"Completed {result['windows']:,} windows · {result['device']}")
        status("completed", windows=result["windows"], device=result["device"])
    except Exception as error:
        traceback.print_exc()
        status("failed", error=str(error) or type(error).__name__)


if __name__ == "__main__":
    execute(Path(sys.argv[1]))
