"""Serve the local Deer Studio interface, its recording tools and model workers."""
from __future__ import annotations

import base64
from contextlib import asynccontextmanager
import hashlib
import html
import os
from pathlib import Path
import re
import secrets
import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from . import __version__, workspace_path
from .field_api import Desktop, router
from .runtime import digest

# Windows file associations can incorrectly label scripts as plain text.
MEDIA_TYPES = {".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml"}
STATIC = Path(__file__).parent / "static"
HOME = {"/", "/field.html", "/static/field.html"}


def _interface():
    """Serve only the files the interface needs, even after an in-place upgrade."""
    try:
        page = (STATIC / "field.html").read_text(encoding="utf-8")
    except OSError as exc:
        raise RuntimeError("Cannot open field.html. Extract the complete Deer Studio release and restart.") from exc
    references = re.findall(r'(?:src|href)="/static/([\w.-]+)', page)
    required = {"field.html", "field.js", "field.css", "startup.js", "landscape.svg", "field_slice_worker.js",
                *references}
    missing = sorted(name for name in required if not (STATIC / name).is_file() or (STATIC / name).is_symlink())
    if missing:
        raise RuntimeError("Missing Deer Studio files: " + ", ".join(missing)
                           + ". Extract the complete release and restart.")
    assets = {name: {"sha256": digest(STATIC / name), "bytes": (STATIC / name).stat().st_size,
                     "media_type": MEDIA_TYPES[Path(name).suffix]}
              for name in sorted(required)}
    build = hashlib.sha256((__version__ + "\n" + "\n".join(
        name + ":" + value["sha256"] for name, value in assets.items())).encode()).hexdigest()[:12]
    # Inline the recovery script before any external assets. Hash the normalized
    # text the browser sees, including on Windows checkouts using CRLF.
    startup = (STATIC / "startup.js").read_text(encoding="utf-8")
    startup_hash = base64.b64encode(hashlib.sha256(startup.encode()).digest()).decode()
    page = page.replace("<!-- STUDIO_STARTUP -->", '<script id="studio-startup">' + startup + '</script>')
    return page, assets, build, startup_hash


def create_app(data_dir: str | Path | None = None) -> FastAPI:
    page, assets, build, startup_hash = _interface()
    root = workspace_path(data_dir)
    desktop = Desktop(root / "field")
    token = secrets.token_urlsafe(32)
    service = {"version": __version__, "build_id": build, "instance_id": uuid.uuid4().hex}
    identity = {**service, "application": "Deer Studio", "process_id": os.getpid(), "ready": True,
                "source_directory": str(Path(__file__).resolve().parent.parent),
                "data_directory": str(root), "assets": assets}
    for key, value in service.items():
        page = page.replace("__STUDIO_" + key.upper() + "__", html.escape(value, quote=True))

    @asynccontextmanager
    async def lifespan(app):
        # The queue owns the workspace lock and stops its active worker on exit.
        with desktop.queue.service():
            try:
                yield
            finally:
                desktop.benchmark.stop()

    app = FastAPI(title="Deer Studio", version=__version__, lifespan=lifespan, openapi_url=None)
    app.state.data_dir = root
    app.state.build_id = build
    app.state.instance_id = service["instance_id"]
    app.include_router(router(desktop))

    @app.middleware("http")
    async def local_request(request: Request, call_next):
        host = request.headers.get("host", "")
        if not re.fullmatch(r"(?:127\.0\.0\.1|localhost|\[::1\])(?::[0-9]{1,5})?", host.lower()):
            return JSONResponse({"detail": "Deer Studio accepts local browser requests only."}, 403)
        origin = request.headers.get("origin")
        if origin and origin != f"{request.url.scheme}://{host}":
            return JSONResponse({"detail": "Open Deer Studio directly in its own browser tab."}, 403)
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            supplied = request.headers.get("x-studio-token", "")
            if not secrets.compare_digest(supplied.encode(), token.encode()):
                return JSONResponse({"detail": "Browser session expired. Reload the page and try again."}, 403)
        response = await call_next(request)
        scripts = "'self'"
        if request.url.path in HOME:
            scripts += " 'sha256-" + startup_hash + "'"
        response.headers.update({
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
            "X-Studio-Version": __version__,
            "X-Studio-Build": build,
            "X-Studio-Instance": service["instance_id"],
            "Content-Security-Policy": f"default-src 'self'; script-src {scripts}; style-src 'self' 'unsafe-inline'; "
                                       "img-src 'self' data:; connect-src 'self'; object-src 'none'; "
                                       "base-uri 'none'; frame-ancestors 'none'",
        })
        return response

    @app.get("/")
    @app.get("/field.html")
    @app.get("/static/field.html")
    def home():
        return HTMLResponse(page)

    @app.api_route("/static/{name}", methods=["GET", "HEAD"])
    def asset(name: str):
        if name not in assets or (STATIC / name).is_symlink() or not (STATIC / name).is_file():
            raise HTTPException(404, "Unknown interface file.")
        return FileResponse(STATIC / name, media_type=assets[name]["media_type"])

    @app.get("/api/status")
    def status():
        # The diagnostics page needs neither a session token nor run history.
        return identity

    @app.get("/api/bootstrap")
    def bootstrap():
        return {"session_token": token, "service": service}

    @app.post("/api/field/benchmark")
    def start_benchmark():
        # Benchmark.start acquires the shared lock and checks imports, jobs and batches.
        return desktop.benchmark.start()

    @app.get("/api/field/benchmark")
    def benchmark_status():
        return desktop.benchmark.get()

    @app.post("/api/field/benchmark/stop")
    def stop_benchmark():
        return desktop.benchmark.stop()

    @app.get("/diagnostics", response_class=HTMLResponse)
    def diagnostics():
        rows = "".join("<tr><th>" + label + "</th><td>" + html.escape(str(identity[key])) + "</td></tr>"
                       for label, key in (("Version", "version"), ("Build", "build_id"),
                                          ("Instance", "instance_id"), ("Process ID", "process_id"),
                                          ("Code folder", "source_directory"), ("Data folder", "data_directory")))
        links = "".join(f'<li><a href="/static/{name}?v={build}">{name}</a> · {info["media_type"]} '
                        f'· {info["bytes"]} bytes</li>' for name, info in assets.items())
        return f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Deer Studio startup diagnostics</title>
<style>
body{{max-width:900px;margin:40px auto;padding:0 24px;font:16px/1.6 system-ui;color:#203c43;background:#f6f8f3}}
h1{{line-height:1.2}}table{{width:100%;border-collapse:collapse;background:white}}
th,td{{text-align:left;vertical-align:top;padding:12px;border-bottom:1px solid #dce4db;overflow-wrap:anywhere}}
th{{width:135px}}a{{color:#1f7068}}
</style>
<h1>Deer Studio startup diagnostics</h1>
<p>Compare the version, build and instance below with the launcher window. This page works without JavaScript.</p>
<p>You can open <strong>Apply model</strong> and try the example before importing your own data.</p>
<table>{rows}</table>
<h2>Interface files</h2><ul>{links}</ul>
<p>If files are missing, stop the launcher, extract the complete release and start Deer Studio again.</p>
<p><a href="/?studio_instance={service['instance_id']}">Open Deer Studio</a> ·
<a href="/api/status">View status JSON</a> · <a href="/diagnostics">Refresh diagnostics</a></p></html>"""

    return app
