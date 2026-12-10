"""Local browser service for the reproducible validation workflow."""
from __future__ import annotations

from contextlib import asynccontextmanager
import base64
import hashlib
import importlib.metadata
import importlib.util
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import threading
import uuid
import zipfile

from fastapi import Body, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from .demo import create_demo
from .runtime import digest, now, read_json, write_json

ACTIVE = {"queued", "running", "cancelling"}
MAX_UPLOAD = 512 * 1024 * 1024


def capabilities() -> dict:
    versions = {}
    for package in ("numpy", "pandas", "scipy", "scikit-learn", "optuna", "xgboost", "xgboost-cpu", "fastapi"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    models = ["random_forest"] if importlib.util.find_spec("sklearn") else []
    if importlib.util.find_spec("xgboost"):
        models.append("xgboost")
    return {"available_models": models, "versions": versions, "max_upload_mb": 512,
            "python": sys.version.split()[0], "local_only": True}


def create_app(data_dir: str | Path | None = None) -> FastAPI:
    from .engine import audit_dataset, default_config, inspect_csv, preview_splits

    root = Path(data_dir or os.environ.get("CZU_STUDIO_DATA", ".validation_studio")).resolve()
    datasets, runs = root / "datasets", root / "runs"
    datasets.mkdir(parents=True, exist_ok=True)
    runs.mkdir(parents=True, exist_ok=True)
    token = secrets.token_urlsafe(32)
    processes: dict[str, subprocess.Popen] = {}
    job_lock = threading.Lock()

    def entity(parent: Path, identifier: str) -> Path:
        if not isinstance(identifier, str) or len(identifier) != 32 or any(c not in "0123456789abcdef" for c in identifier):
            raise HTTPException(404, "Unknown item")
        path = parent / identifier
        if not path.is_dir():
            raise HTTPException(404, "Unknown item")
        return path

    def terminate(identifier: str, status: str):
        path = entity(runs, identifier)
        (path / "cancel.requested").touch()
        process = processes.get(identifier)
        if process and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        value = read_json(path / "status.json", {"id": identifier})
        value.update(status=status, updated_at=now(), finished_at=now(),
                     error="Cancelled by the user." if status == "cancelled" else "The service stopped before this run finished. Start a new run to obtain complete results.")
        write_json(path / "status.json", value)

    @asynccontextmanager
    async def lifespan(app):
        # Never mistake a stale running marker for a successful or resumed run.
        for status_file in runs.glob("*/status.json"):
            value = read_json(status_file, {})
            if value.get("status") in ACTIVE:
                (status_file.parent / "cancel.requested").touch()
                value.update(status="interrupted", updated_at=now(),
                    error="A previous service stopped before completion. Start a new run; no automatic resumption was attempted.")
                write_json(status_file, value)
        yield
        for identifier, process in list(processes.items()):
            if process.poll() is None:
                terminate(identifier, "interrupted")

    app = FastAPI(title="Red Deer Validation Studio", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.state.data_dir = root

    @app.middleware("http")
    async def local_request(request: Request, call_next):
        host = request.url.hostname
        if host not in {"127.0.0.1", "localhost", "::1"}:
            return JSONResponse({"detail": "Validation Studio accepts local browser requests only."}, 403)
        origin = request.headers.get("origin")
        expected = f"{request.url.scheme}://{request.headers.get('host')}"
        if origin and origin != expected:
            return JSONResponse({"detail": "Open Validation Studio directly in its own browser tab."}, 403)
        if request.method not in {"GET", "HEAD", "OPTIONS"} and not secrets.compare_digest(request.headers.get("x-studio-token", ""), token):
            return JSONResponse({"detail": "Browser session expired. Reload the page and try again."}, 403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        script_policy = "'self'"
        if request.url.path == "/revision-review.html":
            review_path = Path(__file__).parent / "static" / "revision-review.html"
            if review_path.exists():
                for body in re.findall(r"<script(?:\s[^>]*)?>([\s\S]*?)</script>", review_path.read_text(encoding="utf-8")):
                    script_policy += " 'sha256-" + base64.b64encode(hashlib.sha256(body.encode()).digest()).decode() + "'"
        response.headers["Content-Security-Policy"] = f"default-src 'self'; script-src {script_policy}; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/api/bootstrap")
    def bootstrap():
        return {"config": default_config(), "capabilities": capabilities(), "session_token": token,
                "workflow_version": 1, "storage": "Local project folder", "study": "Seven-animal red deer validation"}

    def inspect(path: Path):
        try:
            return inspect_csv(str(path))
        except (ValueError, KeyError, UnicodeError, OSError) as exc:
            raise HTTPException(422, f"Could not read this CSV: {exc}") from exc

    def register(directory: Path, filename: str, demo: bool):
        path = directory / "input.csv"
        result = {"id": directory.name, "filename": filename, "demo": demo,
            "created_at": now(), "sha256": digest(path), "bytes": path.stat().st_size,
            "inspection": inspect(path)}
        write_json(directory / "dataset.json", result)
        return result

    @app.post("/api/datasets")
    async def upload(file: UploadFile = File(...)):
        name = Path((file.filename or "data.csv").replace("\\", "/")).name
        if not name.lower().endswith(".csv"):
            raise HTTPException(422, "Choose a CSV file with a header row.")
        directory = datasets / uuid.uuid4().hex
        directory.mkdir()
        size = 0
        try:
            with (directory / "input.csv").open("wb") as stream:
                while chunk := await file.read(1024 * 1024):
                    size += len(chunk)
                    if size > MAX_UPLOAD:
                        raise HTTPException(413, "This browser workflow supports CSV files up to 512 MB. Split recordings into a study input of appropriate size.")
                    stream.write(chunk)
            if not size:
                raise HTTPException(422, "The selected CSV file is empty.")
            return await run_in_threadpool(register, directory, name, False)
        except Exception:
            shutil.rmtree(directory, ignore_errors=True)
            raise
        finally:
            await file.close()

    @app.post("/api/demo")
    def demo():
        directory = datasets / uuid.uuid4().hex
        directory.mkdir()
        create_demo(directory / "input.csv")
        return register(directory, "SYNTHETIC-seven-deer-demo.csv", True)

    @app.get("/api/datasets/{identifier}")
    def dataset(identifier: str):
        return read_json(entity(datasets, identifier) / "dataset.json")

    def checked_config(payload: dict) -> dict:
        config = payload.get("config")
        if not isinstance(config, dict):
            raise HTTPException(422, "A configuration object is required.")
        return config

    @app.post("/api/datasets/{identifier}/audit")
    def audit(identifier: str, payload: dict = Body(...)):
        path = entity(datasets, identifier) / "input.csv"
        try:
            return audit_dataset(str(path), checked_config(payload))
        except (ValueError, TypeError, KeyError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/datasets/{identifier}/splits")
    def splits(identifier: str, payload: dict = Body(...)):
        path = entity(datasets, identifier) / "input.csv"
        try:
            return preview_splits(str(path), checked_config(payload))
        except (ValueError, TypeError, KeyError) as exc:
            raise HTTPException(422, str(exc)) from exc

    def run_state(identifier: str, include_result=True):
        directory = entity(runs, identifier)
        value = read_json(directory / "status.json", {"id": identifier, "status": "failed", "error": "Run status file is unavailable."})
        process = processes.get(identifier)
        if value.get("status") in ACTIVE and process and process.poll() is not None:
            value.update(status="failed", error=f"Worker stopped unexpectedly (exit {process.returncode}); inspect the run log.", updated_at=now())
            write_json(directory / "status.json", value)
        if include_result:
            value["result"] = read_json(directory / "result.json")
            request = read_json(directory / "request.json", {})
            value["config"] = request.get("config")
            log = directory / "worker.log"
            if log.exists():
                with log.open("rb") as stream:
                    stream.seek(max(0, log.stat().st_size-16000))
                    value["logs"] = stream.read().decode("utf-8", errors="replace")
            value["artifacts"] = [str(p.relative_to(directory / "artifacts")).replace(os.sep, "/") for p in sorted((directory / "artifacts").rglob("*")) if p.is_file()]
        return value

    @app.get("/api/runs")
    def list_runs():
        values = [run_state(p.parent.name, False) for p in runs.glob("*/status.json")]
        return {"runs": sorted(values, key=lambda v: v.get("created_at", ""), reverse=True)}

    @app.post("/api/runs")
    def start(payload: dict = Body(...)):
        config = checked_config(payload)
        source = entity(datasets, payload.get("dataset_id", ""))
        audit_result = audit_dataset(str(source / "input.csv"), config)
        if not audit_result.get("ok"):
            raise HTTPException(422, {"message": "Resolve the data and configuration checks before starting.", "audit": audit_result})
        split_result = preview_splits(str(source / "input.csv"), config)
        if not split_result.get("ok"):
            raise HTTPException(422, {"message": "Resolve the validation design checks before starting.", "splits": split_result})
        with job_lock:
            if any(p.poll() is None for p in processes.values()):
                raise HTTPException(409, "A run is already active. Wait for it to finish or cancel it before starting another.")
            directory = runs / uuid.uuid4().hex
            directory.mkdir()
            (directory / "artifacts").mkdir()
            data = read_json(source / "dataset.json")
            # Canonical audited settings are what the worker executes.
            config = audit_result.get("config", config)
            request = {"dataset_path": str(source / "input.csv"), "dataset": {k:v for k,v in data.items() if k != "inspection"},
                       "config": config, "demo": data["demo"]}
            value = {"id": directory.name, "dataset_id": data["id"], "filename": data["filename"],
                "demo": data["demo"], "status": "queued", "created_at": now(), "updated_at": now(),
                "progress": {"stage": "queued", "message": "Starting the validation worker", "completed": 0, "total": 1}}
            write_json(directory / "request.json", request)
            write_json(directory / "status.json", value)
            write_json(directory / "artifacts" / "dataset_provenance.json", request["dataset"])
            with (directory / "worker.log").open("wb") as log:
                try:
                    process = subprocess.Popen([sys.executable, "-m", "validation_studio.worker", str(directory)],
                        cwd=Path(__file__).resolve().parent.parent, stdout=log, stderr=subprocess.STDOUT,
                        env={**os.environ, "PYTHONUNBUFFERED": "1"})
                    processes[directory.name] = process
                except OSError as exc:
                    value.update(status="failed", error=f"Could not start worker: {exc}")
                    write_json(directory / "status.json", value)
                    raise HTTPException(500, value["error"]) from exc
            return value

    @app.get("/api/runs/{identifier}")
    def get_run(identifier: str):
        return run_state(identifier)

    @app.post("/api/runs/{identifier}/cancel")
    def cancel(identifier: str):
        with job_lock:
            value = run_state(identifier, False)
            if value["status"] in ACTIVE:
                terminate(identifier, "cancelled")
        return run_state(identifier)

    @app.get("/api/runs/{identifier}/download")
    def download(identifier: str, include_data: bool = False):
        value = run_state(identifier, False)
        if value["status"] in ACTIVE:
            raise HTTPException(409, "Wait for the run to finish or cancel it before exporting.")
        directory = entity(runs, identifier)
        target = directory / ("validation-with-data.zip" if include_data else "validation-report.zip")
        temporary = directory / (".export-" + uuid.uuid4().hex + ".zip")
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted((directory / "artifacts").rglob("*")):
                if path.is_file():
                    archive.write(path, str(path.relative_to(directory)).replace(os.sep, "/"))
            for name in ("status.json", "result.json", "worker.log"):
                if (directory / name).exists():
                    archive.write(directory / name, name)
            request = read_json(directory / "request.json", {})
            write_json(directory / "export_config.json", request.get("config", {}))
            archive.write(directory / "export_config.json", "config.json")
            archive.writestr("READ_ME.txt", f"Red Deer Validation Studio\nRun status: {value['status']}\nSynthetic demonstration: {value.get('demo', False)}\nRaw data included: {include_data}\nOnly completed study-data runs provide validation estimates. Synthetic results and partial files are not study evidence.\nDataset SHA256 and filename are recorded in artifacts/dataset_provenance.json.\nRe-run from the project with the same dataset and config.json.\nAnimal bootstrap intervals describe observed held-out predictions conditional on these fitted models and seven sampled animals; they do not establish population-wide generalization.\n")
            if include_data:
                # Resolve through the registered ID, never a client-supplied path.
                data_path = entity(datasets, value["dataset_id"]) / "input.csv"
                archive.write(data_path, "input.csv")
        os.replace(temporary, target)
        return FileResponse(target, media_type="application/zip", filename=f"deer-validation-{identifier[:8]}{'-with-data' if include_data else ''}.zip")

    @app.get("/api/runs/{identifier}/files/{filename:path}")
    def artifact(identifier: str, filename: str):
        directory = entity(runs, identifier) / "artifacts"
        path = (directory / filename).resolve()
        if not path.is_relative_to(directory.resolve()) or not path.is_file():
            raise HTTPException(404, "Unknown result file")
        return FileResponse(path, filename=path.name)

    static = Path(__file__).parent / "static"
    if static.exists():
        app.mount("/static", StaticFiles(directory=static), name="static")
        app.mount("/", StaticFiles(directory=static, html=True), name="studio")
    return app
