"""Local browser service for the reproducible validation workflow."""
from __future__ import annotations

from contextlib import asynccontextmanager
import base64
import hashlib
import html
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
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.types import Scope

from .demo import create_demo
from . import __version__
from .author_metadata import parse_metadata, template
from .runtime import digest, now, read_json, write_json, visible_artifact

ACTIVE = {"queued", "running", "cancelling", "pausing"}
PERSISTENT_KINDS = {"overnight", "multitemporal"}
MAX_UPLOAD = 512 * 1024 * 1024


class StudioStaticFiles(StaticFiles):
    """Serve the bundled interface independently of OS file associations.

    Windows registry entries can label JavaScript as text/plain. With nosniff
    the browser then downloads the file but refuses to execute it. Also avoid
    mixing a cached HTML shell with newer scripts after a repository update.
    StaticFiles still performs its normal path-containment and existence checks.
    """

    MEDIA_TYPES = {
        ".html": "text/html", ".js": "text/javascript", ".css": "text/css",
        ".json": "application/json", ".svg": "image/svg+xml",
        ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
        ".ico": "image/x-icon", ".woff": "font/woff", ".woff2": "font/woff2",
    }

    def __init__(self, *args, identity=None, startup_script="", **kwargs):
        super().__init__(*args, **kwargs)
        self.identity = identity
        self.startup_script = startup_script

    def file_response(self, full_path: str | os.PathLike[str], stat_result: os.stat_result,
                      scope: Scope, status_code: int = 200) -> Response:
        if Path(full_path).name == "index.html" and self.identity:
            page = Path(full_path).read_text(encoding="utf-8")
            page = page.replace("<!-- STUDIO_STARTUP -->", '<script id="studio-startup">' + self.startup_script + '</script>')
            for key in ("version", "build_id", "instance_id"):
                page = page.replace("__STUDIO_" + key.upper() + "__", html.escape(str(self.identity[key]), quote=True))
            return HTMLResponse(page, status_code=status_code, headers={"Cache-Control": "no-store"})
        # Return the current body even if an older response supplied validators.
        # A 304 could retain a wrong cached Content-Type or an outdated shell.
        return FileResponse(full_path, status_code=status_code, stat_result=stat_result,
                            media_type=self.MEDIA_TYPES.get(Path(full_path).suffix.lower()),
                            headers={"Cache-Control": "no-store"})


def capabilities() -> dict:
    versions = {}
    for package in ("numpy", "pandas", "scipy", "scikit-learn", "optuna", "xgboost", "xgboost-cpu", "fastapi", "matplotlib"):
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

    static = Path(__file__).parent / "static"
    required_assets = ("index.html", "startup.js", "app.js", "styles.css",
                       "overnight.html", "overnight.js", "overnight.css")
    missing = [name for name in required_assets if not (static / name).is_file()]
    if missing:
        raise RuntimeError("The Validation Studio checkout is incomplete. Missing interface files: "
                           + ", ".join(missing) + ". Update the complete feature branch before starting the launcher.")
    assets = {name: {"sha256": digest(static / name), "bytes": (static / name).stat().st_size,
                     "media_type": StudioStaticFiles.MEDIA_TYPES[Path(name).suffix]}
              for name in required_assets}
    build_id = hashlib.sha256((__version__ + "\n" + "\n".join(
        name + ":" + value["sha256"] for name, value in assets.items())).encode()).hexdigest()[:12]
    startup_script = (static / "startup.js").read_text(encoding="utf-8")
    startup_hash = base64.b64encode(hashlib.sha256(startup_script.encode()).digest()).decode()
    root = Path(data_dir or os.environ.get("CZU_STUDIO_DATA", ".validation_studio")).resolve()
    datasets, runs = root / "datasets", root / "runs"
    datasets.mkdir(parents=True, exist_ok=True)
    runs.mkdir(parents=True, exist_ok=True)
    token = secrets.token_urlsafe(32)
    processes: dict[str, subprocess.Popen] = {}
    # Remember workers inherited from an earlier service only after observing
    # their output lock. A newly launched local worker can briefly have a
    # running marker before Popen is registered or its output lock is acquired.
    inherited_workers: set[str] = set()
    inherited_state_lock = threading.Lock()
    job_lock = threading.Lock()
    service_stopping = threading.Event()

    def launch_worker(directory: Path):
        value = read_json(directory / "status.json", {})
        value.update(status="running", updated_at=now())
        write_json(directory / "status.json", value)
        try:
            with (directory / "worker.log").open("ab") as log:
                process = subprocess.Popen([sys.executable, "-m", "validation_studio.worker", str(directory)],
                    cwd=Path(__file__).resolve().parent.parent, stdout=log, stderr=subprocess.STDOUT,
                    env={**os.environ, "PYTHONUNBUFFERED": "1"})
        except OSError as exc:
            value.update(status="failed", error=f"Could not start worker: {exc}", updated_at=now())
            write_json(directory / "status.json", value)
            raise
        processes[directory.name] = process

    def external_overnight_alive(directory):
        from .overnight import run_lock
        try:
            with run_lock(directory):
                return False
        except ValueError:
            return True

    def inherited_worker_state(directory, value):
        """Reconcile an observed inherited worker that exits after startup.

        Hold the output lock while rereading and updating status: the worker
        may have saved its terminal status between the caller's read and its
        lock release. Queued/waiting jobs and unobserved running markers are
        not failures; the latter can be a local worker's launch window.
        """
        from .overnight import run_lock
        identifier = directory.name
        if identifier in processes or value.get("kind") not in PERSISTENT_KINDS:
            return value, False
        # Do not mistake a simultaneous status poll's short lock for a worker.
        with inherited_state_lock:
            try:
                with run_lock(directory):
                    observed = identifier in inherited_workers
                    if not observed and value.get("status") != "cancelling":
                        return value, False
                    current = read_json(directory / "status.json", value)
                    if current.get("status") in {"running", "pausing", "cancelling"}:
                        cancelled = current["status"] == "cancelling"
                        current.update(status="cancelled" if cancelled else "failed", updated_at=now(), finished_at=now(),
                            error=("Cancelled by the user." if cancelled else
                                   "The inherited worker stopped before finishing. Resume the saved run to reuse its verified work; inspect the run log for details."))
                        write_json(directory / "status.json", current)
                    inherited_workers.discard(identifier)
                    return current, False
            except ValueError:
                if value.get("status") in {"running", "pausing", "cancelling"}:
                    inherited_workers.add(identifier)
                return value, True

    def dispatch_queue():
        # A child dependency is a completed scientific queue, not merely an
        # idle process. Paused/failed parents must never release their child.
        with job_lock:
            if worker_busy():
                return
            waiting = []
            for status_path in runs.glob("*/status.json"):
                value = read_json(status_path, {})
                if value.get("kind") == "multitemporal" and value.get("status") in {"waiting", "queued"}:
                    from .multitemporal import dependency_state, verify_request
                    dependency = dependency_state(status_path.parent)
                    value.update(status=dependency["status"], dependency=dependency,
                        progress={**value.get("progress", {}), "stage": dependency["status"], "message": dependency["message"]})
                    if dependency["ready"]:
                        try:
                            verify_request(status_path.parent, require_parent=True)
                        except (ValueError, KeyError, OSError) as exc:
                            value.update(status="blocked", error=str(exc))
                    write_json(status_path, value)
                if value.get("kind") in PERSISTENT_KINDS and value.get("status") == "queued":
                    waiting.append((value.get("created_at", ""), status_path.parent, value))
            if not waiting:
                return
            _, directory, value = sorted(waiting, key=lambda row: row[0])[0]
            try:
                launch_worker(directory)
            except OSError as exc:
                value.update(status="failed", error=f"Could not start worker: {exc}", updated_at=now())
                write_json(directory / "status.json", value)

    def start_queued():
        # The queue lives on disk and continues without an open browser tab.
        while not service_stopping.wait(1):
            dispatch_queue()

    def entity(parent: Path, identifier: str) -> Path:
        if not isinstance(identifier, str) or len(identifier) != 32 or any(c not in "0123456789abcdef" for c in identifier):
            raise HTTPException(404, "Unknown item")
        path = parent / identifier
        if not path.is_dir():
            raise HTTPException(404, "Unknown item")
        return path

    def worker_busy() -> bool:
        for identifier, process in processes.items():
            if process.poll() is None:
                status = read_json(runs / identifier / "status.json", {}).get("status")
                if status not in ACTIVE:
                    # A worker writes its final status just before Python exits.
                    # Reap that short shutdown rather than rejecting the next
                    # user action after the interface already says completed.
                    try:
                        process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        return True
                else:
                    return True
            else:
                path = runs / identifier / "status.json"
                value = read_json(path, {})
                if value.get("status") in ACTIVE:
                    value.update(status="failed", error=f"Worker stopped unexpectedly (exit {process.returncode}); inspect the run log.", updated_at=now())
                    write_json(path, value)
        for status_path in runs.glob("*/status.json"):
            value = read_json(status_path, {})
            if value.get("kind") in PERSISTENT_KINDS and status_path.parent.name not in processes:
                _, alive = inherited_worker_state(status_path.parent, value)
                if alive:
                    return True
        return False

    def terminate(identifier: str, status: str):
        path = entity(runs, identifier)
        (path / "cancel.requested").touch()
        process = processes.get(identifier)
        if (not process and read_json(path / "status.json", {}).get("kind") in PERSISTENT_KINDS
                and external_overnight_alive(path)):
            value = read_json(path / "status.json", {"id": identifier})
            value.update(status="cancelling", updated_at=now(), finished_at=None,
                         error="Cancellation requested. The inherited worker is still stopping; its output remains locked.")
            write_json(path / "status.json", value)
            return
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
            if value.get("kind") in PERSISTENT_KINDS and value.get("status") in {"queued", "waiting"}:
                continue
            if value.get("kind") in PERSISTENT_KINDS and value.get("status") in ACTIVE and external_overnight_alive(status_file.parent):
                inherited_workers.add(status_file.parent.name)
                continue
            if value.get("status") in ACTIVE:
                (status_file.parent / "cancel.requested").touch()
                value.update(status="interrupted", updated_at=now(),
                    error=("A previous service stopped. Resume the overnight queue to reuse its verified completed folds."
                           if value.get("kind") in PERSISTENT_KINDS else
                           "A previous service stopped before completion. Start a new run; no automatic resumption was attempted."))
                write_json(status_file, value)
        service_stopping.clear()
        queue_thread = threading.Thread(target=start_queued, name="overnight-queue", daemon=True)
        queue_thread.start()
        yield
        service_stopping.set()
        queue_thread.join(timeout=2)
        for identifier, process in list(processes.items()):
            if process.poll() is None:
                terminate(identifier, "interrupted")

    app = FastAPI(title="Red Deer Validation Studio", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.state.data_dir = root
    app.state.build_id = build_id
    app.state.instance_id = uuid.uuid4().hex
    app.state.dispatch_queue = dispatch_queue
    identity = {"application": "Deer Validation Studio", "version": __version__, "build_id": build_id,
                "instance_id": app.state.instance_id, "process_id": os.getpid(), "ready": True,
                "source_directory": str(Path(__file__).resolve().parent.parent),
                "data_directory": str(root), "assets": assets}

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
        response.headers["X-Studio-Version"] = __version__
        response.headers["X-Studio-Build"] = build_id
        response.headers["X-Studio-Instance"] = app.state.instance_id
        script_policy = "'self'"
        if request.url.path in {"/", "/index.html", "/static/index.html"}:
            script_policy += " 'sha256-" + startup_hash + "'"
        if request.url.path in {"/revision-review.html", "/additional-review.html"}:
            review_path = Path(__file__).parent / "static" / request.url.path.lstrip("/")
            if review_path.exists():
                for body in re.findall(r"<script(?:\s[^>]*)?>([\s\S]*?)</script>", review_path.read_text(encoding="utf-8")):
                    script_policy += " 'sha256-" + base64.b64encode(hashlib.sha256(body.encode()).digest()).decode() + "'"
        response.headers["Content-Security-Policy"] = f"default-src 'self'; script-src {script_policy}; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/api/status")
    def status():
        # Intentionally excludes the session token, model data, and run history.
        return identity

    @app.get("/diagnostics", response_class=HTMLResponse)
    def diagnostics():
        rows = "".join("<tr><th>" + label + "</th><td>" + html.escape(str(identity[key])) + "</td></tr>"
                       for label, key in (("Version", "version"), ("Build", "build_id"),
                                          ("Instance", "instance_id"), ("Process ID", "process_id"),
                                          ("Code folder", "source_directory"), ("Data folder", "data_directory")))
        links = "".join('<li><a href="/static/' + name + '?v=' + build_id + '">' + name
                        + '</a> · ' + value["media_type"] + ' · ' + str(value["bytes"]) + ' bytes</li>'
                        for name, value in assets.items() if name != "index.html")
        page = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Studio startup diagnostics</title><style>body{max-width:900px;margin:40px auto;padding:0 24px;font:16px/1.6 system-ui;color:#203c43;background:#f6f8f3}h1{line-height:1.2}table{width:100%;border-collapse:collapse;background:white}th,td{text-align:left;vertical-align:top;padding:12px;border-bottom:1px solid #dce4db;overflow-wrap:anywhere}th{width:135px}a{color:#1f7068}code{overflow-wrap:anywhere}</style>
<h1>Studio startup diagnostics</h1><p>This page works without JavaScript or external stylesheets. Compare the version, build and instance with the launcher window.</p>
<p><strong>No previous dataset or run is required.</strong> Open the workspace and start in Data by importing the repository training file or uploading a CSV or ZIP.</p><table>'''
        page += rows + '</table><h2>Interface files</h2><ul>' + links + '</ul>'
        page += '<p>A missing interface file indicates an incomplete or different checkout. Stop the launcher, update the feature branch, and restart from its code folder.</p>'
        page += '<p><a href="/?studio_instance=' + identity["instance_id"] + '">Open workspace</a> · <a href="/api/status">View status JSON</a> · <a href="/diagnostics">Refresh diagnostics</a></p></html>'
        return HTMLResponse(page, headers={"Cache-Control": "no-store"})

    @app.get("/api/bootstrap")
    def bootstrap():
        from .experiments import default_plan
        return {"config": default_config(), "capabilities": capabilities(), "session_token": token,
                "workflow_version": 3, "campaign_plan": default_plan(), "storage": "Local project folder", "study": "Seven-animal red deer validation",
                "service": {key: identity[key] for key in ("version", "build_id", "instance_id")}}

    def inspect(path: Path):
        try:
            return inspect_csv(str(path))
        except (ValueError, KeyError, UnicodeError, OSError) as exc:
            raise HTTPException(422, f"Could not read this CSV: {exc}") from exc

    def register(directory: Path, filename: str, demo: bool, provenance=None):
        from .study_data import profile_csv, write_source_audit
        path = directory / "input.csv"
        result = {"id": directory.name, "filename": filename, "demo": demo,
            "created_at": now(), "sha256": digest(path), "bytes": path.stat().st_size,
            "inspection": inspect(path)}
        result["profile"] = profile_csv(path) if not demo else {"recognized": False, "config": None}
        if provenance:
            result["source_provenance"] = provenance
        if result["profile"].get("recognized"):
            if result["profile"].get("readiness", {}).get("can_run"):
                source_audit = write_source_audit(path, directory / "source_audit", result["profile"])
                result["profile"]["audit_files"] = [{**item,
                    "url": f"/api/datasets/{directory.name}/source-audit/{item['filename']}"}
                    for item in source_audit["files"]]
                result["profile"]["source_audit_summary"] = source_audit["summary"]
            else:
                result["profile"]["audit_files"] = []
                result["profile"]["source_audit_summary"] = {"status": "pending",
                    "note": "Correct the reported source errors before generating a derived timestamp audit. The uploaded CSV remains unchanged."}
            write_json(directory / "study_profile.json", result["profile"])
        write_json(directory / "dataset.json", result)
        return result

    @app.post("/api/datasets")
    async def upload(file: UploadFile = File(...)):
        name = Path((file.filename or "data.csv").replace("\\", "/")).name
        archive_upload = name.lower().endswith(".zip")
        if not archive_upload and not name.lower().endswith(".csv"):
            raise HTTPException(422, "Choose a CSV with a header row, or a ZIP containing the study's XGB_all_logger.csv.")
        directory = datasets / uuid.uuid4().hex
        directory.mkdir()
        size = 0
        try:
            uploaded = directory / ("source.zip" if archive_upload else "input.csv")
            with uploaded.open("wb") as stream:
                while chunk := await file.read(1024 * 1024):
                    size += len(chunk)
                    if size > MAX_UPLOAD:
                        raise HTTPException(413, "The browser supports CSV or ZIP uploads up to 512 MB; the selected decompressed CSV must also fit this limit.")
                    stream.write(chunk)
            if not size:
                raise HTTPException(422, "The selected input file is empty.")
            provenance = None
            if archive_upload:
                from .study_data import extract_archive_csv
                try:
                    imported = await run_in_threadpool(extract_archive_csv, uploaded, directory / "input.csv")
                except (ValueError, OSError) as exc:
                    raise HTTPException(422, str(exc)) from exc
                provenance = imported["provenance"]
                provenance["archive_name"] = name
                name = Path(imported["selected_member"]).name
                uploaded.unlink()
            return await run_in_threadpool(register, directory, name, False, provenance)
        except Exception:
            shutil.rmtree(directory, ignore_errors=True)
            raise
        finally:
            await file.close()

    @app.get("/api/study-data")
    def repository_study_data():
        from .study_data import inspect_archive
        source = Path(__file__).resolve().parent.parent / "example_data" / "merge_train_data_ID.zip"
        if not source.is_file():
            return {"available": False, "path": "example_data/merge_train_data_ID.zip",
                    "message": "The study archive is absent in this checkout. Download the branch's example data or upload the ZIP/CSV."}
        try:
            inventory = inspect_archive(source)
        except (ValueError, OSError) as exc:
            return {"available": False, "path": "example_data/merge_train_data_ID.zip", "message": str(exc)}
        return {"available": True, "path": "example_data/merge_train_data_ID.zip", "inventory": inventory,
                "suggested_csv_member": inventory.get("suggested_csv_member"),
                "message": "Import only the combined CSV. Individual DT suffixes define validation groups; logger prefixes identify reused hardware. Timing is audited without changing the source rows."}

    @app.post("/api/study-data/import")
    def import_repository_study_data(payload: dict = Body(default=None)):
        from .study_data import extract_archive_csv
        source = Path(__file__).resolve().parent.parent / "example_data" / "merge_train_data_ID.zip"
        if not source.is_file():
            raise HTTPException(404, "The repository study archive is absent. Upload the provided ZIP or CSV instead.")
        directory = datasets / uuid.uuid4().hex
        directory.mkdir()
        try:
            imported = extract_archive_csv(source, directory / "input.csv", (payload or {}).get("member"))
            provenance = imported["provenance"] | {"repository_path": "example_data/merge_train_data_ID.zip"}
            return register(directory, Path(imported["selected_member"]).name, False, provenance)
        except (ValueError, OSError) as exc:
            shutil.rmtree(directory, ignore_errors=True)
            raise HTTPException(422, str(exc)) from exc
        except Exception:
            shutil.rmtree(directory, ignore_errors=True)
            raise

    @app.post("/api/demo")
    def demo():
        directory = datasets / uuid.uuid4().hex
        directory.mkdir()
        create_demo(directory / "input.csv")
        return register(directory, "SYNTHETIC-seven-deer-demo.csv", True)

    @app.get("/api/datasets/{identifier}")
    def dataset(identifier: str):
        return read_json(entity(datasets, identifier) / "dataset.json")

    @app.get("/api/datasets/{identifier}/source-audit/{filename}")
    def source_audit_file(identifier: str, filename: str):
        directory = entity(datasets, identifier)
        record = read_json(directory / "dataset.json", {})
        known = {item["filename"] for item in record.get("profile", {}).get("audit_files", [])}
        source_audit = directory / "source_audit"
        path = (source_audit / filename).resolve()
        if filename not in known or not path.is_relative_to(source_audit.resolve()) or not path.is_file():
            raise HTTPException(404, "Unknown source audit file")
        return FileResponse(path, filename=filename)

    @app.get("/api/templates/{filename}")
    def metadata_template(filename: str):
        try:
            path = template(filename)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc
        return FileResponse(path, filename=filename, media_type="text/csv")

    @app.get("/api/datasets/{identifier}/metadata")
    def get_metadata(identifier: str):
        directory = entity(datasets, identifier)
        return read_json(directory / "author_metadata.json") or parse_metadata()

    @app.post("/api/datasets/{identifier}/metadata")
    def set_metadata(identifier: str, payload: dict = Body(...)):
        directory = entity(datasets, identifier)
        record = parse_metadata(payload.get("animal_csv", ""), payload.get("annotation_csv", ""))
        if not record["validation"]["ok"]:
            raise HTTPException(422, {"message": "Correct the author metadata before saving.", "validation": record["validation"]})
        write_json(directory / "author_metadata.json", record)
        return record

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

    @app.post("/api/datasets/{identifier}/campaign-plan")
    def campaign_plan(identifier: str, payload: dict = Body(...)):
        from .experiments import plan_experiments
        path = entity(datasets, identifier) / "input.csv"
        plan = payload.get("plan")
        if not isinstance(plan, dict):
            raise HTTPException(422, "A prespecified comparison plan is required.")
        try:
            return plan_experiments(str(path), checked_config(payload), plan)
        except (ValueError, TypeError, KeyError) as exc:
            raise HTTPException(422, str(exc)) from exc

    def run_state(identifier: str, include_result=True):
        directory = entity(runs, identifier)
        value = read_json(directory / "status.json", {"id": identifier, "status": "failed", "error": "Run status file is unavailable."})
        process = processes.get(identifier)
        if value.get("status") in ACTIVE and process and process.poll() is not None:
            value.update(status="failed", error=f"Worker stopped unexpectedly (exit {process.returncode}); inspect the run log.", updated_at=now())
            write_json(directory / "status.json", value)
        if value.get("kind") in PERSISTENT_KINDS and not process:
            value, _ = inherited_worker_state(directory, value)
        if include_result:
            value["result"] = read_json(directory / "result.json")
            request = read_json(directory / "request.json", {})
            value["config"] = request.get("config")
            value["campaign"] = request.get("campaign")
            if request.get("kind") in PERSISTENT_KINDS:
                value["plan"] = request.get("plan")
            if request.get("kind") == "overnight":
                from .overnight import ten_hz_retirement_info
                value["ten_hz_retirement"] = ten_hz_retirement_info(directory)
            value["metadata_validation"] = request.get("metadata", {}).get("validation")
            log = directory / "worker.log"
            if log.exists():
                with log.open("rb") as stream:
                    stream.seek(max(0, log.stat().st_size-16000))
                    value["logs"] = stream.read().decode("utf-8", errors="replace")
            value["artifacts"] = [str(p.relative_to(directory / "artifacts")).replace(os.sep, "/") for p in sorted((directory / "artifacts").rglob("*")) if visible_artifact(p, directory / "artifacts")]
        return value

    @app.get("/api/overnight")
    def overnight_home():
        from .overnight import automatic_threads, DEFAULT_HOURS
        values = [run_state(p.parent.name, False) for p in runs.glob("*/status.json")]
        values.sort(key=lambda v: v.get("created_at", ""), reverse=True)
        sources = [read_json(p, {}) for p in datasets.glob("*/dataset.json")]
        sources.sort(key=lambda d: d.get("created_at", ""), reverse=True)
        return {"default_hours": DEFAULT_HOURS, "threads": automatic_threads(),
                "datasets": [{k: d.get(k) for k in ("id", "filename", "demo", "created_at", "sha256")} for d in sources],
                "runs": values, "active_run": next((v for v in values if v.get("status") in ACTIVE), None),
                "study_available": (Path(__file__).resolve().parent.parent / "example_data" / "merge_train_data_ID.zip").is_file()}

    def overnight_plan_for(source: Path):
        from .overnight import analysis_identity, automatic_threads, build_plan
        record = read_json(source / "dataset.json", {})
        cached = read_json(source / "overnight_plan.json")
        if (cached and cached.get("analysis_identity") == analysis_identity()
                and cached.get("source", {}).get("sha256") == digest(source / "input.csv")
                and cached.get("config", {}).get("tuning", {}).get("threads") == automatic_threads()):
            return cached
        plan = build_plan(source / "input.csv", record)
        write_json(source / "overnight_plan.json", plan)
        return plan

    @app.post("/api/datasets/{identifier}/overnight-plan")
    def prepare_overnight(identifier: str):
        try:
            return overnight_plan_for(entity(datasets, identifier))
        except (ValueError, OSError, KeyError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/overnight/start")
    def start_overnight(payload: dict = Body(...)):
        from .overnight import checked_hours, initialize_run, DEFAULT_HOURS
        source = entity(datasets, payload.get("dataset_id"))
        try:
            hours = checked_hours(payload.get("hours", DEFAULT_HOURS))
            plan = overnight_plan_for(source)
            if not plan["ok"]:
                raise HTTPException(422, {"message": "The fixed primary design needs attention.", "plan": plan})
            with job_lock:
                # Repeated clicks and browser retries return the existing queue;
                # they never create a second copy of the same scientific plan.
                for status_path in sorted(runs.glob("*/status.json"), key=lambda p: p.stat().st_mtime, reverse=True):
                    prior = read_json(status_path, {})
                    if prior.get("kind") == "overnight" and prior.get("plan_id") == plan["plan_id"]:
                        return run_state(status_path.parent.name)
                directory = runs / uuid.uuid4().hex
                data = read_json(source / "dataset.json", {})
                author = read_json(source / "author_metadata.json", {})
                metadata = parse_metadata(author.get("animal_csv", ""), author.get("annotation_csv", ""),
                                          study=plan["config"].get("metadata", {}))
                value = initialize_run(directory, source / "input.csv", data, plan, hours=hours, metadata=metadata)
                if worker_busy():
                    value["progress"]["message"] = "Queued after the current run; it will start automatically when that worker exits."
                    write_json(directory / "status.json", value)
                else:
                    launch_worker(directory)
                return value
        except (ValueError, OSError, KeyError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/runs/{identifier}/pause")
    def pause_overnight(identifier: str):
        with job_lock:
            directory = entity(runs, identifier)
            value = run_state(identifier, False)
            if value.get("kind") not in PERSISTENT_KINDS:
                raise HTTPException(422, "This pause action is for the overnight queue. Existing manual runs retain their own controls.")
            if value.get("status") in ACTIVE or value.get("status") == "waiting":
                (directory / "pause.requested").touch()
                process = processes.get(identifier)
                live = bool(process and process.poll() is None) or external_overnight_alive(directory)
                value.update(status="pausing" if live else "paused", updated_at=now())
                message = ("Pause requested. The current report step will finish and save before stopping."
                           if value.get("operation") == "finish_without_10hz" else
                           "Pause requested. The current outer fold will finish and save before stopping.")
                value["progress"] = {**value.get("progress", {}), "message": message}
                write_json(directory / "status.json", value)
            return run_state(identifier)

    def queue_finish_without_10hz(identifier, directory, value, request):
        """Queue report-only recovery while retaining the original frozen request."""
        from .overnight import run_lock, ten_hz_retirement_info
        if request.get("kind") != "overnight":
            raise HTTPException(422, "Select an overnight revision containing the withdrawn 0.1-second test.")
        if value.get("status") in ACTIVE:
            if value.get("operation") == "finish_without_10hz":
                return run_state(identifier)
            raise HTTPException(409, "Pause the current overnight worker before finishing without the 0.1-second test.")
        try:
            with run_lock(directory):
                info = ten_hz_retirement_info(directory)
                if info.get("already_withdrawn") and value.get("status") == "completed":
                    return run_state(identifier)
                if not info.get("eligible"):
                    raise HTTPException(409, info.get("reason", "The retained analyses are not ready for report-only recovery."))
                (directory / "pause.requested").unlink(missing_ok=True)
                (directory / "cancel.requested").unlink(missing_ok=True)
                value.update(status="queued", operation="finish_without_10hz", error=None,
                             finished_at=None, updated_at=now())
                value["progress"] = {"stage": "finalizing", "message": "Verifying saved analyses and completing reports without the withdrawn 0.1-second test.",
                                     "completed": 0, "total": 1}
                write_json(directory / "status.json", value)
        except (ValueError, OSError, KeyError) as exc:
            raise HTTPException(409, str(exc)) from exc
        if not worker_busy():
            try:
                launch_worker(directory)
            except OSError as exc:
                raise HTTPException(500, f"Could not start report-only recovery: {exc}") from exc
        return run_state(identifier)

    @app.post("/api/runs/{identifier}/finish-without-10hz")
    def finish_without_10hz(identifier: str):
        with job_lock:
            directory = entity(runs, identifier)
            return queue_finish_without_10hz(identifier, directory, run_state(identifier, False),
                                            read_json(directory / "request.json", {}))

    @app.post("/api/runs/{identifier}/resume")
    def resume_overnight(identifier: str, payload: dict = Body(default=None)):
        from .overnight import checked_hours, verify_request, run_lock, DEFAULT_HOURS
        with job_lock:
            directory = entity(runs, identifier)
            value = run_state(identifier, False)
            request = read_json(directory / "request.json", {})
            if request.get("kind") not in PERSISTENT_KINDS:
                raise HTTPException(422, "Only overnight queues have compatible fold checkpoints. Your previous manual run is preserved.")
            if value.get("status") in ACTIVE or value.get("status") == "completed":
                return run_state(identifier)
            if request.get("kind") == "overnight" and value.get("operation") == "finish_without_10hz":
                return queue_finish_without_10hz(identifier, directory, value, request)
            try:
                if request.get("kind") == "multitemporal":
                    from .multitemporal import verify_request as verify_child
                    verify_child(directory, request)
                else:
                    verify_request(request)
                with run_lock(directory):
                    pass
                request["hours"] = (DEFAULT_HOURS if request.get("kind") == "multitemporal" else
                                    checked_hours((payload or {}).get("hours", DEFAULT_HOURS)))
            except (ValueError, OSError) as exc:
                raise HTTPException(409, str(exc)) from exc
            (directory / "pause.requested").unlink(missing_ok=True)
            (directory / "cancel.requested").unlink(missing_ok=True)
            value.update(status="waiting" if request.get("kind") == "multitemporal" else "queued",
                         error=None, finished_at=None, updated_at=now())
            value["progress"] = {"stage": "queued", "message": "Resuming verified folds when the current worker has finished", "completed": 0, "total": 1}
            write_json(directory / "request.json", request)
            write_json(directory / "status.json", value)
            if request.get("kind") != "multitemporal" and not worker_busy():
                try:
                    launch_worker(directory)
                except OSError as exc:
                    value.update(status="failed", error=f"Could not start worker: {exc}")
                    write_json(directory / "status.json", value)
                    raise HTTPException(500, value["error"]) from exc
            return run_state(identifier)

    @app.get("/api/runs/{identifier}/multitemporal")
    def temporal_child(identifier: str):
        entity(runs, identifier)
        children = [(read_json(p, {}), p.parent) for p in runs.glob("*/status.json")]
        children = [(v, p) for v, p in children if v.get("kind") == "multitemporal" and v.get("parent_run_id") == identifier]
        if children:
            _, directory = max(children, key=lambda item: (item[0].get("created_at", ""), item[1].name))
            value = run_state(directory.name)
            try:
                from .multitemporal import analysis_identity
                saved = read_json(directory / "request.json", {}).get("plan", {}).get("analysis_identity")
                compatible = saved == analysis_identity()
                value["compatibility"] = {"compatible": compatible,
                    "can_create_new": not compatible and value["status"] not in ACTIVE,
                    "reason": None if compatible else "The saved additional test uses earlier analysis code or numerical software. A new fixed comparison keeps its existing files intact."}
            except (ValueError, OSError) as exc:
                value["compatibility"] = {"compatible": False, "can_create_new": False, "reason": str(exc)}
            return {"run": value}
        return {"run": None}

    @app.post("/api/runs/{identifier}/multitemporal")
    def add_temporal_child(identifier: str, payload: dict = Body(default=None)):
        from .multitemporal import build_plan, initialize_run
        if payload:
            raise HTTPException(422, "This additional test has fixed settings; no model options are accepted.")
        parent = entity(runs, identifier)
        with job_lock:
            # One child per parent and current frozen plan. A software update
            # may create a fresh comparison without altering old checkpoints.
            try:
                plan = build_plan(parent)
            except (ValueError, KeyError, OSError) as exc:
                raise HTTPException(422, str(exc)) from exc
            for status_path in runs.glob("*/status.json"):
                value = read_json(status_path, {})
                if value.get("kind") == "multitemporal" and value.get("parent_run_id") == identifier:
                    if value.get("plan_id") == plan["plan_id"]:
                        return run_state(status_path.parent.name)
                    if value.get("status") in ACTIVE or external_overnight_alive(status_path.parent):
                        raise HTTPException(409, "The earlier additional-test worker must finish or stop before a new compatible comparison can be created.")
            try:
                child = runs / uuid.uuid4().hex
                initialize_run(child, parent, plan=plan)
            except (ValueError, KeyError, OSError) as exc:
                raise HTTPException(422, str(exc)) from exc
            return run_state(child.name)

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
        campaign = payload.get("campaign")
        plan = None
        if campaign is not None:
            if not isinstance(campaign, dict):
                raise HTTPException(422, "The comparison plan must be an object.")
            from .experiments import plan_experiments
            plan = plan_experiments(str(source / "input.csv"), audit_result.get("config", config), campaign)
            if not plan.get("ok") or not plan.get("can_run"):
                raise HTTPException(422, {"message": "Resolve or explicitly exclude unavailable comparisons before starting.", "plan": plan})
        author = read_json(source / "author_metadata.json", {})
        metadata = parse_metadata(author.get("animal_csv", ""), author.get("annotation_csv", ""),
                                  study=config.get("metadata", {}), known_animals={a["animal_id"] for a in audit_result["animals"]})
        if not metadata["validation"]["ok"]:
            raise HTTPException(422, {"message": "Author metadata need correction.", "validation": metadata["validation"]})
        with job_lock:
            if worker_busy():
                raise HTTPException(409, "A run is already active. Wait for it to finish or cancel it before starting another.")
            directory = runs / uuid.uuid4().hex
            directory.mkdir()
            (directory / "artifacts").mkdir()
            data = read_json(source / "dataset.json")
            # Canonical audited settings are what the worker executes.
            config = audit_result.get("config", config)
            request = {"dataset_path": str(source / "input.csv"), "dataset": {k:v for k,v in data.items() if k != "inspection"},
                       "config": config, "demo": data["demo"], "kind": "campaign" if campaign is not None else "single",
                       "campaign": campaign, "metadata": metadata}
            value = {"id": directory.name, "dataset_id": data["id"], "filename": data["filename"],
                "kind": request["kind"], "operation": "analysis",
                "demo": data["demo"], "status": "queued", "created_at": now(), "updated_at": now(),
                "progress": {"stage": "queued", "message": "Starting the validation worker", "completed": 0, "total": 1}}
            write_json(directory / "request.json", request)
            write_json(directory / "status.json", value)
            write_json(directory / "artifacts" / "dataset_provenance.json", request["dataset"])
            if plan:
                write_json(directory / "planned_comparisons.json", plan)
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

    @app.post("/api/runs/{identifier}/report")
    def regenerate_report(identifier: str, payload: dict = Body(default=None)):
        payload = payload or {}
        with job_lock:
            if worker_busy():
                raise HTTPException(409, "Wait for the active run or report to finish, or cancel it first.")
            directory = entity(runs, identifier)
            value = run_state(identifier, False)
            existing = (read_json(directory / "analysis_result.json") or read_json(directory / "result.json") or
                        read_json(directory / "artifacts" / "report.json"))
            if not existing or existing.get("status") != "completed":
                raise HTTPException(409, "A completed analysis is required to generate its figures and tables.")
            request = read_json(directory / "request.json")
            if payload.get("use_current_metadata"):
                source = entity(datasets, value["dataset_id"])
                author = read_json(source / "author_metadata.json", {})
                metadata = parse_metadata(author.get("animal_csv", ""), author.get("annotation_csv", ""),
                    study=payload.get("study_metadata", request.get("config", {}).get("metadata", {})))
            else:
                metadata = request.get("metadata") or parse_metadata(study=request.get("config", {}).get("metadata", {}))
            if not metadata["validation"]["ok"]:
                raise HTTPException(422, {"message": "Author metadata need correction.", "validation": metadata["validation"]})
            # Keep the original model/config request intact. The report records
            # the separately selected author-record snapshot and source hashes.
            write_json(directory / "report_request.json", {"metadata": metadata, "created_at": now(),
                "use_current_metadata": bool(payload.get("use_current_metadata")), "source_analysis_sha256": digest(directory / "analysis_result.json") if (directory / "analysis_result.json").exists() else None})
            (directory / "cancel.requested").unlink(missing_ok=True)
            value.update(status="queued", operation="report", error=None, updated_at=now(),
                progress={"stage": "publication", "message": "Regenerating figures and tables from the completed analysis", "completed": 0, "total": 1})
            write_json(directory / "status.json", value)
            with (directory / "worker.log").open("ab") as log:
                try:
                    processes[identifier] = subprocess.Popen([sys.executable, "-m", "validation_studio.worker", str(directory), "--report-only"],
                        cwd=Path(__file__).resolve().parent.parent, stdout=log, stderr=subprocess.STDOUT,
                        env={**os.environ, "PYTHONUNBUFFERED": "1", "MPLBACKEND": "Agg"})
                except OSError as exc:
                    value.update(status="failed", error=f"Could not start report worker: {exc}")
                    write_json(directory / "status.json", value)
                    raise HTTPException(500, value["error"]) from exc
            return run_state(identifier)

    @app.get("/api/runs/{identifier}")
    def get_run(identifier: str):
        return run_state(identifier)

    def manuscript_selection(primary_scenario_id=None, scenario_ids=None):
        return {"primary_scenario_id": primary_scenario_id,
                "scenario_ids": [part for part in scenario_ids.split(",") if part] if scenario_ids is not None else None}

    @app.get("/api/runs/{identifier}/manuscript")
    def get_manuscript_review(identifier: str, primary_scenario_id: str | None = None, scenario_ids: str | None = None):
        from .manuscript_store import get_manuscript
        try:
            return get_manuscript(entity(runs, identifier), manuscript_selection(primary_scenario_id, scenario_ids))
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/runs/{identifier}/manuscript")
    def save_manuscript_review(identifier: str, payload: dict = Body(...)):
        from .manuscript_store import ReviewConflict, save_manuscript
        try:
            return save_manuscript(entity(runs, identifier), payload)
        except ReviewConflict as exc:
            raise HTTPException(409, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/runs/{identifier}/manuscript/decisions/{fingerprint}")
    def previous_manuscript_decisions(identifier: str, fingerprint: str):
        from .manuscript_store import historical_decisions
        try:
            state = historical_decisions(entity(runs, identifier), fingerprint)
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(404, str(exc)) from exc
        return JSONResponse(state, headers={"Content-Disposition": f'attachment; filename="manuscript-decisions-{fingerprint[:12]}.json"'})

    @app.get("/api/runs/{identifier}/manuscript/export")
    def download_manuscript(identifier: str, format: str = "html", primary_scenario_id: str | None = None, scenario_ids: str | None = None):
        from .manuscript_store import export_manuscript
        if format not in {"json", "md", "html"}:
            raise HTTPException(422, "Choose JSON, Markdown or HTML for the manuscript export.")
        try:
            content, wrapper = export_manuscript(entity(runs, identifier), format, manuscript_selection(primary_scenario_id, scenario_ids))
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        name = f"manuscript-{identifier[:8]}-{wrapper['source_fingerprint'][:8]}.{format}"
        media = {"json": "application/json", "md": "text/markdown", "html": "text/html"}[format]
        return Response(content, media_type=media, headers={"Content-Disposition": f'attachment; filename="{name}"'})

    @app.post("/api/runs/{identifier}/cancel")
    def cancel(identifier: str):
        with job_lock:
            value = run_state(identifier, False)
            if value["status"] in ACTIVE or (value.get("kind") == "multitemporal" and value["status"] in {"waiting", "paused", "blocked"}):
                terminate(identifier, "cancelled")
        return run_state(identifier)

    @app.get("/api/runs/{identifier}/download")
    def download(identifier: str, include_data: bool = False):
        value = run_state(identifier, False)
        if value["status"] in ACTIVE or value.get("kind") in PERSISTENT_KINDS and external_overnight_alive(entity(runs, identifier)):
            raise HTTPException(409, "Wait for the run to finish or cancel it before exporting.")
        directory = entity(runs, identifier)
        target = directory / ("validation-with-data.zip" if include_data else "validation-report.zip")
        temporary = directory / (".export-" + uuid.uuid4().hex + ".zip")
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted((directory / "artifacts").rglob("*")):
                if visible_artifact(path, directory / "artifacts"):
                    archive.write(path, str(path.relative_to(directory)).replace(os.sep, "/"))
            for name in ("status.json", "result.json", "worker.log"):
                if (directory / name).exists():
                    archive.write(directory / name, name)
            request = read_json(directory / "request.json", {})
            write_json(directory / "export_config.json", request.get("config", {}))
            archive.write(directory / "export_config.json", "config.json")
            if request.get("campaign") is not None:
                write_json(directory / "export_campaign.json", request["campaign"])
                archive.write(directory / "export_campaign.json", "campaign.json")
            archive.writestr("READ_ME.txt", f"Red Deer Validation Studio\nRun status: {value['status']}\nSynthetic demonstration: {value.get('demo', False)}\nFull uploaded source CSV included: {include_data}\nThe short source excerpt used in the signal figure and the source data for figures/tables are included.\nOnly completed study-data runs provide validation estimates. Synthetic results and partial files are not study evidence.\nDataset SHA256 and filename are recorded in artifacts/dataset_provenance.json.\nRe-run with the same dataset, config.json and campaign.json when present.\nAnimal bootstrap intervals describe observed held-out predictions conditional on these fitted models and sampled animals; they do not establish population-wide generalization.\n")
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
        if not path.is_relative_to(directory.resolve()) or not visible_artifact(path, directory.resolve()):
            raise HTTPException(404, "Unknown result file")
        return FileResponse(path, filename=path.name)

    @app.get("/api/runs/{identifier}/view/{filename:path}")
    def view_artifact(identifier: str, filename: str):
        directory = entity(runs, identifier) / "artifacts"
        path = (directory / filename).resolve()
        if not path.is_relative_to(directory.resolve()) or not visible_artifact(path, directory.resolve()):
            raise HTTPException(404, "Unknown result file")
        if path.suffix.lower() in {".csv", ".md", ".json", ".tex"}:
            # Relative table/draft links in an offline HTML packet also work
            # when that packet is opened through the local report viewer.
            return FileResponse(path, filename=path.name)
        if path.suffix.lower() not in {".html", ".png", ".svg", ".pdf", ".jpg", ".jpeg", ".txt"}:
            raise HTTPException(415, "Download this artifact to inspect its data.")
        return FileResponse(path, content_disposition_type="inline")

    if static.exists():
        app.mount("/static", StudioStaticFiles(directory=static, identity=identity, startup_script=startup_script), name="static")
        app.mount("/", StudioStaticFiles(directory=static, html=True, identity=identity, startup_script=startup_script), name="studio")
    return app

