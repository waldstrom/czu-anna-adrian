"""Local desktop API. Uploads are recordings only, never executable model archives."""
from __future__ import annotations

import csv
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from typing import Literal
import uuid
from zipfile import ZIP_DEFLATED, ZipFile

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool

from . import __version__
from .field_benchmark import Benchmark
from .field_jobs import ID, selections, trace
from .field_queue import BatchQueue
from .recording_parts import DISK_RESERVE, MAX_UPLOAD_BYTES as LIMIT, InsufficientSpace, prepare_parts
from .runtime import digest, now, read_json, write_json
from .study_models import MODEL_IDS, ROOT as MODELS

PROJECT = MODELS.parent
EXAMPLES = PROJECT / "example_data"
SAMPLE = EXAMPLES / "revision-dataset" / "032_DT1_3.txt"
STREAM_ROWS = 200_000
EXAMPLE_FILES = {"preview.json", "archive.json", "recordings.json", "explanation_revision_data.xlsx"}
STUDY_FILES = {"overall.csv", "classes.csv", "animals.csv", "importance.csv", "pr.csv", "evaluation.json",
               "timings.csv", "comparisons.csv", "sampling.csv", "provenance.json", "paper_example.csv",
               "paper_series.json", "paper_series.csv", "sensor_shap.json"}


class Range(BaseModel):
    source: str
    animal: str = Field(default="", max_length=100)
    first: int = Field(default=1, ge=1)
    last: int | None = Field(default=None, ge=1)


class TimeInterval(BaseModel):
    # Wall clock represented as integer milliseconds. The browser and server
    # both avoid applying a local time zone or daylight-saving conversion.
    start: int = Field(ge=-9_223_372_036_854, le=9_223_372_036_854)
    stop: int = Field(ge=-9_223_372_036_854, le=9_223_372_036_854)


class Overview(TimeInterval):
    ranges: list[Range]
    preview_signal: bool = False
    step: int = Field(ge=1000, le=31_536_000_000)
    vedba_source: Literal["calculated", "ddmt"] = "calculated"


class Analysis(BaseModel):
    ranges: list[Range]
    labels: str | None = None
    model: str | None = None
    mode: Literal["inference", "training", "finetune"] = "inference"
    use_mag: bool = False
    device: Literal["cpu", "auto", "cuda"] = "auto"
    rounds: int = Field(default=80, ge=1, le=500)
    learning_rate: float = Field(default=.1, ge=.001, le=1)
    depth: int = Field(default=5, ge=1, le=10)
    threshold: float = Field(default=0, ge=0, le=1)
    vedba_source: Literal["calculated", "ddmt"] = "calculated"
    interval: TimeInterval | None = None
    loao: bool = True


def prepare(path, name, directory, rate, paper, start, stop, thumb, *, source_offset=0):
    from .field_timeline import index_part
    from .recordings import load_recording
    clock = []
    frame, audit = load_recording(path, rate_hz=rate, paper_codes=paper, start_row=start,
                                  stop_row=stop, thumb=thumb, source_offset=source_offset,
                                  clock_sink=lambda times, edges: clock.extend((times, edges)))
    audit.update(index_part(directory, frame, *clock))
    if audit["needs_id"]:
        # Keep identically named files in separate folders distinct during inference.
        provisional = name.rsplit(".", 1)[0]
        frame["animal_id"] = provisional
        audit["animals"] = [provisional]
    table = directory / "samples.parquet"
    frame.to_parquet(table, index=False, row_group_size=64_000)
    frame.to_csv(directory / "samples.csv.gz", index=False,
                 compression={"method": "gzip", "compresslevel": 1})
    write_json(directory / "trace.json", trace(frame))
    info = {**audit, "name": name, "id": directory.name, "sha256": digest(path),
            "table_sha256": digest(table), "source_start": start, "source_stop": stop,
            "example": path == SAMPLE, "declared_rate": rate, "study_codes": paper, "thumb": thumb, "created": now()}
    write_json(directory / "source.json", info)
    return info


def _find(root, key):
    if not ID.fullmatch(key) or not (root / key).is_dir():
        raise HTTPException(404, "This local item is unavailable.")
    return root / key


def _send(root, name, allowed, *, download_as=None):
    if name not in allowed or not (root / name).is_file() or (root / name).is_symlink():
        raise HTTPException(404, "Unknown file or incomplete analysis.")
    return FileResponse(root / name, filename=download_as or name)


def _batch_zip(stream, jobs, batch, kind):
    """Archive complete outputs from one snapshot, including a record of omissions."""
    from .field_ethogram import codebook, write_ethograms
    # The queue returns detached records. No lock is held while compressing.
    with ZipFile(stream, "w", ZIP_DEFLATED, compresslevel=1) as archive:
        for index, item in enumerate(batch["items"], 1):
            status = item.pop("run", None) or {}
            if item["status"] != "completed":
                continue
            key = item["job"]
            if (not key or not ID.fullmatch(key) or status.get("batch_id") != batch["id"]
                    or status.get("status") != "completed"):
                raise ValueError("A saved batch result is unavailable. Check Run history.")
            job = jobs / key
            result = read_json(job / "result.json") or {}
            slug = re.sub(r"[^A-Za-z0-9_-]+", "-", Path(item["name"]).stem).strip("-")[:60]
            folder = f"{index:04d}-{slug}-{key[:8]}/"
            files = ("predictions.csv", "bouts.csv", "time_budgets.csv") if kind == "csv" else ("bouts.csv",)
            for filename in files:
                path = job / "outputs" / filename
                if (filename not in result.get("files", []) or path.is_symlink() or not path.is_file()
                        or job.is_symlink() or path.parent.is_symlink()):
                    raise ValueError(f"Missing {filename} for batch file {index}.")
                if kind == "csv":
                    archive.write(path, folder + filename)
                else:
                    try:
                        codebook(result)
                    except ValueError as exc:
                        item["export_error"] = str(exc)
                        continue
                    write_ethograms(archive, path, result, key, folder=folder)
                item["folder"] = folder
        archive.writestr("manifest.json", json.dumps(batch, indent=2, ensure_ascii=False))


def _stream_export(stream, filename):
    length = stream.tell()
    stream.seek(0)
    return StreamingResponse(iter(lambda: stream.read(64 * 1024), b""),
        media_type="application/zip" if filename.endswith(".zip") else "text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"', "Content-Length": str(length)},
        background=BackgroundTask(stream.close))


def _study_recording(stem, *, scratch=None):
    """Require the manifest bytes. Only the benchmark can supply a private scratch folder."""
    if not re.fullmatch(r"[0-9]{3}_DT[1-7](?:_[2-4])?", stem):
        raise HTTPException(404, "Unknown paper recording.")
    archive = read_json(EXAMPLES / "archive.json")
    if not isinstance(archive, dict):
        raise HTTPException(409, "Study checksums are unavailable. Restore the original archive.json.")
    key = f"revision-dataset/{stem}.txt"
    path = EXAMPLES / key
    if key not in archive:
        raise HTTPException(404, "Unknown paper recording.")
    if not path.is_file() or path.is_symlink() or path.parent.is_symlink():
        raise HTTPException(404, f"Missing original recording {path.name}. Restore the complete study folder.")
    expected = archive[key]
    actual = digest(path)
    if actual == expected:
        return path, expected
    if scratch is not None:
        # A text checkout or editor can add CRLF or a UTF-8 BOM. Never edit
        # the study folder or let the reader see an unverified recording.
        copy = scratch / path.name
        with path.open("rb") as source, copy.open("xb") as target:
            for i, line in enumerate(source):
                if i == 0:
                    line = line.removeprefix(b"\xef\xbb\xbf")
                target.write(line.replace(b"\r\n", b"\n"))
        if digest(copy) == expected:
            return copy, expected
        copy.unlink()
    raise HTTPException(409, f"Checksum mismatch for {path.name}. Restore example_data/{key} from "
                             f"the same release as archive.json. SHA-256 starts with {actual[:12]}, "
                             f"expected {str(expected)[:12]}.")


class Desktop:
    def __init__(self, root):
        self.sources = root / "sources"
        self.labels = root / "labels"
        self.jobs = root / "jobs"
        for path in (self.sources, self.labels, self.jobs):
            path.mkdir(parents=True, exist_ok=True)
        self.process = None
        self.current = None
        self.lock = threading.RLock()
        self.importing = threading.Lock()
        self.import_status = {}
        self.queue = BatchQueue(self, Analysis)
        self.benchmark = Benchmark(self)

    def check(self):
        with self.lock:
            if not self.process:
                return False
            code = self.process.poll()
            if code is None:
                return True
            path = self.current / "status.json"
            status = read_json(path)
            if status["status"] in ("queued", "running"):
                write_json(path, {**status, "status": "failed", "updated": now(),
                                  "error": f"Worker exited with code {code}. Check the console, RAM and CUDA setup."})
            self.process = None
            return False

    def stop(self):
        with self.lock:
            if self.check():
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
                path = self.current / "status.json"
                status = read_json(path)
                if status["status"] in ("queued", "running"):
                    write_json(path, {**status, "status": "stopped", "updated": now()})
                self.process = None

    def references(self, spec):
        model = None if spec.mode == "training" else spec.model
        synthetic = False
        if spec.mode == "finetune" and model in MODEL_IDS:
            raise HTTPException(422, "Study models are read only. Continue a completed local fit.")
        if spec.mode != "training" and model not in MODEL_IDS:
            if not model:
                raise HTTPException(422, "Choose a fitted model.")
            previous = _find(self.jobs, model)
            parent = read_json(previous / "status.json", {})
            if parent.get("status") != "completed" or not (previous / "outputs/model.ubj").exists():
                raise HTTPException(422, "Choose a completed training run.")
            synthetic = parent.get("synthetic", False)
        if spec.mode == "finetune" and spec.loao:
            raise HTTPException(422, "A base model can include held-out animals. Disable validation for fine-tuning.")
        labels = None
        if spec.labels:
            labels = read_json(_find(self.labels, spec.labels) / "info.json")
            if not labels or labels.get("id") != spec.labels:
                raise HTTPException(422, "Attach the original label CSV again.")
        return model, synthetic, labels

    def launch(self, spec, *, batch_id=None, job_id=None):
        with self.lock:
            self.benchmark.require_idle()
            self.queue.require_owner(batch_id)
            if self.check() and read_json(self.current / "status.json")["status"] == "completed":
                # Results are committed before interpreter shutdown has finished.
                try:
                    self.process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    pass
            if self.check():
                raise HTTPException(409, "Another analysis is running. Wait or stop it in Run history.")
            if spec.mode != "inference" and (spec.interval or spec.vedba_source != "calculated"):
                raise HTTPException(422, "Time selection and DDMT VeDBA are inference options only.")
            selection = [r.model_dump() for r in spec.ranges]
            try:
                from .field_timeline import time_ranges
                requested = time_ranges(self.sources, selection, spec.interval.model_dump()) if spec.interval else selection
                ranges = selections(self.sources, requested, inference=spec.mode == "inference")
            except (ValueError, OSError) as exc:
                raise HTTPException(422, str(exc)) from exc
            if spec.vedba_source == "ddmt" and any(not r["input"].get("ddmt_available") for r in ranges):
                raise HTTPException(422, "Each selected recording needs valid original DDMT VeDBA. "
                                    "Choose calculated VeDBA or re-import the original data.")
            if spec.mode == "training" and spec.loao and any(
                    item["input"].get("needs_id") and not item["animal"].strip() for item in ranges):
                raise HTTPException(422, "Set a biological animal ID for each recording without a source ID.")
            model, fitted_synthetic, labels = self.references(spec)
            synthetic = any(item["input"].get("synthetic", False) for item in ranges)
            if synthetic and not all(item["input"].get("synthetic") for item in ranges):
                raise HTTPException(422, "Keep the synthetic example separate from recorded animals.")
            synthetic = synthetic or fitted_synthetic
            if shutil.disk_usage(self.jobs).free < 1024**3:
                raise HTTPException(507, "Free at least 1 GiB of disk space before running.")
            job = self.jobs / (job_id or uuid.uuid4().hex)
            job.mkdir()
            status = {"id": job.name, "created": now(), "status": "queued", "mode": spec.mode,
                      "model": model, "source": ranges[0]["input"]["name"], "ranges": len(ranges),
                      "synthetic": synthetic, "validated": spec.mode == "training" and spec.loao}
            if batch_id:
                status["batch_id"] = batch_id
            if spec.mode == "inference":
                status.update(threshold=spec.threshold, vedba_source=spec.vedba_source,
                              interval=spec.interval.model_dump() if spec.interval else None)
            write_json(job / "status.json", status)
            write_json(job / "request.json", {"version": __version__, "model": model, "ranges": ranges,
                                             "selection": selection if spec.interval else None,
                                             "labels": labels,
                                             "options": spec.model_dump(exclude={"model", "ranges", "labels"})})
            self.current = job
            try:
                with (job / "console.log").open("wb") as log:
                    self.process = subprocess.Popen(
                        [sys.executable, "-u", "-m", "deer_studio.field_jobs", str(job)],
                        cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT,
                        env={**os.environ, "PYTHONIOENCODING": "utf-8", "OPENBLAS_NUM_THREADS": "1"})
            except OSError as exc:
                write_json(job / "status.json", {**status, "status": "failed", "error": str(exc)})
                raise HTTPException(500, f"Could not start worker: {exc}") from exc
            return status


def router(desktop):
    api = APIRouter(prefix="/api/field")
    sources, jobs = desktop.sources, desktop.jobs

    @api.get("/models/{model_id}")
    def model_metadata(model_id: str):
        if model_id not in MODEL_IDS:
            raise HTTPException(404, "Unknown study model.")
        return _send(MODELS / model_id, "model.json", {"model.json"})

    @api.post("/synthetic")
    def synthetic():
        """Run the same preparation and provenance checks as a real local recording."""
        from .demo import create_demo

        desktop.benchmark.require_idle()
        if not desktop.importing.acquire(blocking=False):
            raise HTTPException(409, "Wait for the current import to finish.")
        try:
            def mark_demo(*args, **kwargs):
                return {**prepare(*args, **kwargs), "synthetic": True}

            with tempfile.TemporaryDirectory(prefix="demo-", dir=sources.parent) as temp:
                path = Path(temp) / "Synthetic-deer.csv"
                create_demo(path)
                return prepare_parts(path, path.name, sources, None, False, 0, None, False, mark_demo)[0]
        except InsufficientSpace as exc:
            raise HTTPException(507, str(exc)) from exc
        finally:
            desktop.importing.release()

    @api.get("/study/{name}")
    def study(name: str):
        if name == "preview.json" and SAMPLE.is_file():
            from .recordings import preview_mapping
            preview = read_json(EXAMPLES / name)
            audit = preview["audit"]
            audit.update(preview_mapping(SAMPLE, paper_codes=True))
            audit["ddmt_available"] = audit["supplied_vedba"]
            audit["warnings"] = [s for s in audit.get("warnings", []) if "VeDBA ignored" not in s]
            return preview
        if name == "paper_example.png":
            return FileResponse(MODELS / name, media_type="image/png")
        if name.endswith(".txt"):
            path, _ = _study_recording(name[:-4])
            return FileResponse(path, filename=path.name)
        if name in {"CITATION.cff", "LICENSE"}:
            return _send(PROJECT, name, {"CITATION.cff", "LICENSE"})
        if name.startswith("roc_auc_"):
            return _send(MODELS / "roc_auc", name.removeprefix("roc_auc_"),
                         {"overall.csv", "classes.csv", "animals.csv"}, download_as=name)
        if name in EXAMPLE_FILES:
            return _send(EXAMPLES, name, EXAMPLE_FILES)
        return _send(MODELS, name, STUDY_FILES)

    @api.get("/hardware")
    def hardware(probe: bool = False):
        from .field_engine import hardware
        report = hardware(probe=probe)
        if not probe and "profile" in report:
            report["cuda_ready"] = report["profile"] == "cuda"
            report["detail"] = "Run the benchmark to retest the active installation."
        return report

    @api.get("/import-status")
    def import_status():
        return desktop.import_status

    @api.post("/labels")
    async def labels(request: Request, name: str = "labels.csv"):
        from .field_labels import MAX_BYTES, read_intervals
        if len(name) > 256 or not name.isprintable() or not name.lower().endswith((".csv", ".tsv")):
            raise HTTPException(422, "Choose a label CSV or TSV.")
        data = bytearray()
        async for block in request.stream():
            if len(data) + len(block) > MAX_BYTES:
                raise HTTPException(413, "Choose a label CSV up to 8 MiB.")
            data.extend(block)
        try:
            table = await run_in_threadpool(read_intervals, bytes(data))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        destination = desktop.labels / uuid.uuid4().hex
        destination.mkdir()
        (destination / "labels.csv").write_bytes(data)
        info = dict(id=destination.name, name=name, intervals=len(table),
                    animals=table.animal_id.nunique(), sha256=hashlib.sha256(data).hexdigest())
        write_json(destination / "info.json", info)
        return info

    @api.post("/column-mapping")
    async def column_mapping(request: Request, name: str, paper: bool = False, thumb: bool = False):
        from .recordings import preview_mapping
        suffix = Path(name).suffix.lower()
        if suffix not in {".csv", ".txt", ".tsv", ".col", ".bin", ".raw"}:
            raise HTTPException(422, "Unsupported recording type.")
        prefix = bytearray()
        async for block in request.stream():
            if len(prefix) + len(block) > 65536:
                raise HTTPException(413, "Send only the first 64 KiB for column mapping.")
            prefix.extend(block)
        with tempfile.TemporaryDirectory(prefix="mapping-", dir=sources.parent) as temp:
            path = Path(temp) / ("header" + suffix)
            path.write_bytes(prefix)
            try:
                return preview_mapping(path, paper_codes=paper, thumb=thumb)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc

    @api.post("/calendar")
    def source_calendar(ranges: list[Range]):
        from .field_calendar import recording_calendar
        try:
            return recording_calendar(sources, ranges)
        except (ValueError, OSError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @api.post("/timeline/bounds")
    def source_bounds(ranges: list[Range]):
        from .field_timeline import recording_bounds
        try:
            return recording_bounds(sources, ranges)
        except (ValueError, OSError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @api.post("/timeline")
    def source_timeline(spec: Overview):
        from .field_timeline import recording_profile
        try:
            return recording_profile(sources, spec.ranges, spec.start, spec.stop, spec.step, spec.vedba_source,
                                     preview_signal=spec.preview_signal)
        except (ValueError, OSError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @api.post("/sources")
    async def upload(request: Request, name: str = "", sample: bool = False, rate: float | None = None,
                     paper: bool = False, thumb: bool = False, start: int = 0, stop: int | None = None,
                     collection: str = "", folder_ids: bool = False, study_id: str | None = None,
                     stream: bool = False,
                     slice_offset: int | None = Query(None, ge=0, le=10**12),
                     slice_size: int | None = Query(None, ge=1, le=2**53 - 1),
                     slice_modified: int = Query(0, ge=0, le=2**53 - 1)):
        if slice_offset is not None and (sample or study_id or start or stop is not None or not slice_size):
            raise HTTPException(422, "Select a single original file and one time interval.")
        if collection and not ID.fullmatch(collection):
            raise HTTPException(422, "Invalid import identifier.")
        if study_id is not None:
            if sample or name or start or stop is not None or rate is not None or thumb or folder_ids:
                raise HTTPException(422, "Select one complete paper recording by study_id without upload settings.")
            async for block in request.stream():
                if block:
                    raise HTTPException(422, "Leave the upload body empty when importing a paper recording.")
            name, paper = study_id + ".txt", True
        elif sample:
            name, paper, rate = SAMPLE.name, True, None
        # A directory picker submits relative names for display and provenance only.
        # All local file paths use generated identifiers and a fixed extension list.
        suffix = Path(name).suffix.lower()
        if (len(name) > 1024 or any(c in name for c in "\\:\r\n\x00") or
                any(part in ("", ".", "..") for part in name.split("/"))):
            raise HTTPException(422, "Choose a recording with a valid relative file name.")
        if suffix not in {".csv", ".txt", ".tsv", ".bin", ".col", ".raw"}:
            raise HTTPException(422, "Select a DDMT CSV, TXT, TSV or supported Wildbyte recording.")
        if not (0 <= start and (stop is None or start < stop)):
            raise HTTPException(422, "Choose a valid source row interval.")
        read_part = prepare
        deferred = stream and suffix not in {".raw", ".bin"}
        if deferred:
            from .field_stream import prepare_stream
            read_part = prepare_stream
        desktop.benchmark.require_idle()
        if not desktop.importing.acquire(blocking=False):
            raise HTTPException(409, "Another import is running. Wait for it to finish.")
        try:
            size = 0
            declared = int(request.headers.get("content-length", 0))
            available = shutil.disk_usage(sources).free - DISK_RESERVE
            checked = 0
            # A complete upload temporarily coexists with its replayable raw
            # parts. A partial selection can be much smaller than the upload.
            copies = 2 if start == 0 and stop is None else 1

            def check_size(count):
                if count > LIMIT:
                    raise HTTPException(413, f"Recording exceeds the {LIMIT // 1024**3} GiB part capacity.")
                if count * copies > available:
                    raise HTTPException(507, "Insufficient disk space for the upload and local copies. "
                                        "Free space for the prepared data and keep at least 1 GiB in reserve.")

            check_size(declared)
            with tempfile.TemporaryDirectory(prefix="incoming-", dir=sources.parent) as temp:
                if sample or study_id is not None:
                    path, source_sha256 = await run_in_threadpool(
                        _study_recording, SAMPLE.stem if sample else study_id)
                else:
                    path = Path(temp) / ("upload" + suffix)
                    checksum = hashlib.sha256()
                    with path.open("wb") as target:
                        async for block in request.stream():
                            # Recheck storage during long uploads, including
                            # chunked requests with no declared content length.
                            if size + len(block) - checked >= 16 * 1024**2:
                                available = size + shutil.disk_usage(sources).free - DISK_RESERVE
                                checked = size
                            size += len(block)
                            check_size(size)
                            checksum.update(block)
                            target.write(block)
                            desktop.import_status = {"bytes": size, "total_bytes": declared or None,
                                                     "deferred": deferred}
                    if not size:
                        raise HTTPException(422, "Empty file. Select a recording with sensor observations.")
                    if declared and size != declared:
                        raise HTTPException(422, "The upload was incomplete. Choose the original file and retry.")
                    if slice_offset is not None and size > slice_size:
                        raise HTTPException(422, "The selected slice exceeds the original file size.")
                    source_sha256 = checksum.hexdigest()

                def report(source_path, *args, **kwargs):
                    if slice_offset is not None:
                        kwargs["source_offset"] = kwargs.get("source_offset", 0) + slice_offset
                    info = read_part(source_path, *args, **kwargs)
                    if sample:
                        info["example"] = True
                    if slice_offset is not None:
                        info["file_slice"] = dict(offset=slice_offset, original_bytes=slice_size,
                                                  modified_ms=slice_modified, transferred_bytes=size)
                    if source_path == path and info["sha256"] != source_sha256:
                        raise HTTPException(409, "Recording changed during import. Restore the source and retry.")
                    if study_id is not None:
                        info.update(study_id=study_id, example=False)
                    if collection:
                        info["collection"] = collection
                    if folder_ids and name.count("/") > 1 and info["needs_id"]:
                        animal = name.split("/")[-2].strip()
                        if 0 < len(animal) <= 100:
                            info["suggested_animal"] = animal
                    return info

                def progress(status):
                    desktop.import_status = {**status, "deferred": deferred}

                progress({"rows": 0})
                items = await run_in_threadpool(
                    prepare_parts, path, name, sources, rate, paper, start, stop, thumb, report,
                    source_sha256=source_sha256, progress=progress,
                    target_rows=STREAM_ROWS if deferred else None)
                return items[0] if len(items) == 1 else {"parts": items}
        except InsufficientSpace as exc:
            raise HTTPException(507, f"{name}: {exc}") from exc
        except (ValueError, OSError, KeyError, OverflowError, MemoryError) as exc:
            if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
                raise HTTPException(507, "Disk full during import. Free space and retry.") from exc
            raise HTTPException(422, f"{name}: {exc or type(exc).__name__}") from exc
        finally:
            desktop.import_status = {}
            desktop.importing.release()

    @api.get("/sources/{key}/{name}")
    def prepared(key: str, name: str):
        return _send(_find(sources, key), name, {"source.json", "trace.json", "samples.csv.gz"})

    @api.delete("/sources/{key}")
    def remove_source(key: str):
        with desktop.lock:
            desktop.queue.protect_source(key)
            if desktop.check():
                raise HTTPException(409, "Wait until the active job has finished.")
            shutil.rmtree(_find(sources, key))
            return {"removed": key}

    def snapshot(path):
        record = read_json(path)
        if (record and record["status"] in ("running", "queued") and
                path.parent != desktop.current and not desktop.queue.reader):
            record.update(status="interrupted", error="A previous Studio closed. Start a new analysis.")
        return record

    @api.get("/history")
    def history():
        desktop.check()
        records = []
        for path in jobs.glob("*/status.json"):
            status = snapshot(path)
            if not status:
                continue
            records.append(status)
        batches = desktop.queue.history()
        return {**({"batches": batches} if batches else {}),
                "jobs": sorted(records, key=lambda j: j["created"], reverse=True),
                "sources": sorted((read_json(path) for path in sources.glob("*/source.json")),
                                  key=lambda s: s["created"], reverse=True)}

    @api.post("/batches")
    def queue(spec: Analysis):
        with desktop.lock:
            desktop.benchmark.require_idle()
            return desktop.queue.create(spec)

    @api.get("/batches/{key}")
    def batch(key: str):
        return desktop.queue.get(key)

    @api.get("/batches/{key}/export/{kind}")
    def batch_export(key: str, kind: Literal["csv", "ddmt"]):
        snapshot = desktop.queue.get(key)
        if not any(i["status"] == "completed" for i in snapshot["items"]):
            raise HTTPException(409, "Wait for the first completed recording.")
        stream = tempfile.SpooledTemporaryFile(max_size=2**20, dir=jobs)
        try:
            _batch_zip(stream, jobs, snapshot, kind)
            return _stream_export(stream, f"batch-{key[:8]}-{kind}.zip")
        except (ValueError, KeyError, TypeError, OverflowError, csv.Error, OSError) as exc:
            stream.close()
            if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
                raise HTTPException(507, "Free disk space for the batch archive.") from exc
            detail = str(exc) if isinstance(exc, ValueError) else "Cannot read the saved batch outputs."
            raise HTTPException(422, detail) from exc

    @api.post("/batches/{key}/{action}")
    def change_batch(key: str, action: Literal["pause", "resume", "retry", "cancel"], item: int | None = None):
        with desktop.lock:
            desktop.benchmark.require_idle()
            return desktop.queue.change(key, action, item)

    @api.post("/jobs")
    def run(spec: Analysis):
        return desktop.launch(spec)

    @api.get("/jobs/{key}")
    def status(key: str):
        desktop.check()
        job = _find(jobs, key)
        status = snapshot(job / "status.json")
        if status["status"] == "completed":
            status["result"] = read_json(job / "result.json")
            if (status.get("mode") == "inference" and status["result"]
                    and "bouts.csv" in status["result"].get("files", [])):
                from .field_ethogram import codebook
                try:
                    status["ddmt_codes"] = codebook(status["result"])
                except ValueError as exc:
                    status["ddmt_error"] = str(exc)
        elif status["status"] == "running" and status["mode"] == "inference":
            status["activity"] = read_json(job / "activity.json")
        if (job / "console.log").exists():
            with (job / "console.log").open("rb") as stream:
                stream.seek(max(0, os.fstat(stream.fileno()).st_size - 12000))
                status["console"] = stream.read().decode("utf-8", "replace")
        return status

    def activity_job(key):
        job = _find(jobs, key)
        status = snapshot(job / "status.json")
        if not status or status["status"] not in {"running", "completed"}:
            raise HTTPException(409, "Activity is unavailable for this run. Check Run history.")
        info = read_json(job / "activity.json")
        if not info:
            raise HTTPException(404, "No indexed predictions. Wait for a batch or start a new analysis.")
        return job, info, status

    @api.get("/jobs/{key}/activity")
    def activity(key: str):
        from .field_activity import overview
        job, info, _ = activity_job(key)
        view = overview(job)
        if not view:
            raise HTTPException(404, "Activity unavailable. Check the run and local storage.")
        return {**info, **view}

    @api.get("/jobs/{key}/profile")
    def job_profile(key: str, start: int, stop: int, step: int, session: int | None = None):
        from .field_activity import profile
        job, _, record = activity_job(key)
        if record["status"] != "completed" or record["mode"] != "inference":
            raise HTTPException(409, "Choose a completed inference for the behaviour overview.")
        try:
            return profile(job, session, start, stop, step)
        except (ValueError, OverflowError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @api.get("/jobs/{key}/activity/{session}")
    def activity_view(key: str, session: int, start: float = 0, stop: float | None = None,
                      offset: int = Query(0, ge=0, le=2**63-1), limit: int = Query(300, ge=1, le=5000),
                      label: str = Query("", max_length=128)):
        from .field_activity import detail
        job, _, _ = activity_job(key)
        try:
            return detail(job, session, start=start, stop=stop, offset=offset, limit=limit, label=label)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @api.get("/jobs/{key}/activity/{session}/visible.csv")
    def visible(key: str, session: int, start: float = 0, stop: float | None = None):
        from .field_activity import export_csv
        job, _, status = activity_job(key)
        if status["status"] != "completed":
            raise HTTPException(409, "Wait until the run finishes before exporting observations.")
        try:
            stream = export_csv(job, session, start=start, stop=stop)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return StreamingResponse(stream, media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="windows-{key[:7]}-{session + 1}.csv"'})

    @api.get("/jobs/{key}/ethogram")
    def ethogram(key: str, session: int | None = Query(None, ge=0)):
        from .field_ethogram import write_ethograms
        job = _find(jobs, key)
        record = snapshot(job / "status.json")
        if not record or record.get("mode") != "inference" or record["status"] != "completed":
            raise HTTPException(409, "Choose a completed inference run for DDMT export.")
        result = read_json(job / "result.json") or {}
        path = job / "outputs/bouts.csv"
        if "bouts.csv" not in result.get("files", []) or not path.is_file() or path.is_symlink():
            raise HTTPException(404, "The full bout table is unavailable for this run.")
        if session is not None and session >= (len(result.get("sessions") or []) or 1):
            raise HTTPException(404, "Unknown recording.")
        # Validate before sending headers. Large exports spill to disk, outside the
        # saved outputs, and concurrent downloads never share a temporary file.
        stream = tempfile.SpooledTemporaryFile(max_size=2**20, dir=job)
        try:
            filename = write_ethograms(stream, path, result, key, session)
            return _stream_export(stream, filename)
        except (ValueError, KeyError, TypeError, OverflowError, csv.Error, OSError) as exc:
            stream.close()
            if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
                raise HTTPException(507, "Free disk space before exporting DDMT files.") from exc
            detail = str(exc) if isinstance(exc, ValueError) else "Cannot read the saved bout table."
            raise HTTPException(422, detail) from exc

    @api.get("/jobs/{key}/comparison")
    def comparison(key: str, session: int | None = None, animal: str | None = None,
                   start: float = 0, stop: float | None = None, threshold: float = 0):
        from .field_comparison import compare
        job, info, status = activity_job(key)
        if (status["status"] == "completed" and animal is None and session is None
                and start == 0 and stop is None and threshold == info["threshold"]):
            saved = read_json(job / "outputs/comparison.json")
            if saved:
                return saved
        try:
            return compare(job, info["classes"], session=session, animal=animal,
                           start=start, stop=stop, threshold=threshold)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @api.get("/jobs/{key}/sessions/{index}")
    def session(key: str, index: int):
        job = _find(jobs, key)
        offsets = read_json(job / "offsets.json", [])
        if not (0 <= index < len(offsets)) or not (job / "result.json").is_file():
            raise HTTPException(404, "Unknown session.")
        with (job / "sessions.jsonl").open("rb") as stream:
            stream.seek(offsets[index])
            return json.loads(stream.readline())

    @api.post("/jobs/{key}/stop")
    def stop(key: str):
        with desktop.lock:
            if desktop.current != _find(jobs, key):
                raise HTTPException(409, "This job is no longer active.")
            desktop.stop()
            return status(key)

    @api.get("/jobs/{key}/files/{name}")
    def output(key: str, name: str):
        job = _find(jobs, key)
        if name in {"console.log", "request.json", "result.json"}:
            return _send(job, name, {name})
        return _send(job / "outputs", name, read_json(job / "result.json", {}).get("files", []))

    return api
