"""Bundled UI assets must execute independently of Windows MIME registrations."""
from __future__ import annotations

import base64
import hashlib
import html
from html.parser import HTMLParser
import mimetypes
import os
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi.testclient import TestClient

from validation_studio.server import create_app
from validation_studio import __version__
from validation_studio import server as service


RESOURCES = {
    "/": "text/html",
    "/index.html": "text/html",
    "/static/index.html": "text/html",
    "/revision-review.html": "text/html",
    "/additional-review.html": "text/html",
    "/static/startup.js": "text/javascript",
    "/static/app.js": "text/javascript",
    "/static/styles.css": "text/css",
}


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path / "workspace"), base_url="http://127.0.0.1:8765") as value:
        yield value


@pytest.mark.parametrize("poisoned", [False, True], ids=["normal-mime-map", "wrong-windows-mime-map"])
def test_bundled_assets_have_explicit_mime_and_preserve_security(client, monkeypatch, poisoned):
    if poisoned:
        # Python's mimetypes initialization can import these values from the
        # Windows registry. Simulate that platform input without changing it.
        mimetypes.init()
        for extension in (".js", ".css", ".html"):
            monkeypatch.setitem(mimetypes.types_map, extension, "text/plain")
        assert mimetypes.guess_type("app.js")[0] == "text/plain"
    for path, expected in RESOURCES.items():
        response = client.get(path)
        assert response.status_code == 200, path
        assert response.headers["content-type"].split(";", 1)[0] == expected, path
        assert "no-store" in response.headers.get("cache-control", ""), path
        assert response.headers["x-content-type-options"] == "nosniff", path
        policy = response.headers["content-security-policy"]
        scripts = next(part.strip() for part in policy.split(";") if part.strip().startswith("script-src "))
        assert "'self'" in scripts, path
        assert "'unsafe-inline'" not in scripts, path
        assert "'unsafe-eval'" not in scripts, path
        assert "object-src 'none'" in policy, path


@pytest.mark.parametrize("path", ["/", "/static/index.html", "/static/startup.js", "/static/app.js", "/static/styles.css", "/revision-review.html", "/additional-review.html"])
def test_bundled_conditional_requests_deliver_current_body(client, path):
    first = client.get(path)
    assert first.status_code == 200
    validators = {}
    if "etag" in first.headers:
        validators["If-None-Match"] = first.headers["etag"]
    if "last-modified" in first.headers:
        validators["If-Modified-Since"] = first.headers["last-modified"]
    # Still exercise the conditional-request path if a future implementation
    # removes validators entirely. A far-future date must not yield a 304.
    validators.setdefault("If-Modified-Since", "Wed, 31 Dec 2098 23:59:59 GMT")
    second = client.get(path, headers=validators)
    assert second.status_code == 200
    assert "no-store" in second.headers.get("cache-control", "")
    assert second.headers["content-type"] == first.headers["content-type"]
    assert second.content == first.content


@pytest.mark.parametrize("path", [
    "/static/does-not-exist.js",
    "/static/%2e%2e/server.py",
    "/static/%2e%2e/%2e%2e/requirements-studio.txt",
    "/static/%2e%2e%5cserver.py",
])
def test_bundled_static_delivery_keeps_not_found_and_containment(client, path):
    response = client.get(path)
    assert response.status_code == 404
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["content-type"].split(";", 1)[0] != "text/javascript"
    assert "def create_app" not in response.text


class PageInspection(HTMLParser):
    def __init__(self, page):
        super().__init__()
        self.elements = []
        self.scripts = []
        self.current_script = None
        self.feed(page)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        self.elements.append((tag, attrs))
        if tag == "script":
            self.current_script = {"attrs": attrs, "body": ""}
            self.scripts.append(self.current_script)

    def handle_endtag(self, tag):
        if tag == "script":
            self.current_script = None

    def handle_data(self, data):
        if self.current_script is not None:
            self.current_script["body"] += data


def test_status_identifies_exact_build_and_instance_without_a_session_token(client):
    response = client.get("/api/status")
    assert response.status_code == 200
    status = response.json()
    assert status["version"] == __version__
    assert status["ready"] is True
    assert status["build_id"] == client.app.state.build_id
    assert status["instance_id"] == client.app.state.instance_id
    assert status["process_id"] == os.getpid()
    assert status["source_directory"] == str(Path(service.__file__).resolve().parent.parent)
    assert status["data_directory"] == str(client.app.state.data_dir)
    assert set(status["assets"]) == {"field.html", "field.js", "field_import.js", "field_paper.js", "field_activity.js", "field_results.js", "field.css", "landscape.svg", "index.html", "startup.js", "app.js", "styles.css",
                                     "field_mapping.css", "field_slice.css", "field_slice.js", "field_slice_worker.js",
                                     "field_timeline.css", "field_timeline.js",
                                     "field_queue.css", "field_queue.js",
                                     "field_benchmark.css", "field_benchmark.js",
                                     "overnight.html", "overnight.js", "overnight.css", "workbench.js", "workbench.css"}
    for name, asset in status["assets"].items():
        contents = (Path(service.__file__).parent / "static" / name).read_bytes()
        assert asset["sha256"] == hashlib.sha256(contents).hexdigest()
        assert asset["bytes"] == len(contents)
        assert asset["media_type"] == service.StudioStaticFiles.MEDIA_TYPES[Path(name).suffix]
    assert "session_token" not in response.text
    bootstrap = client.get("/api/bootstrap").json()
    assert bootstrap["session_token"] not in response.text
    assert bootstrap["service"] == {key: status[key] for key in ("version", "build_id", "instance_id")}
    assert response.headers["x-studio-version"] == status["version"]
    assert response.headers["x-studio-build"] == status["build_id"]
    assert response.headers["x-studio-instance"] == status["instance_id"]
    assert "no-store" in response.headers["cache-control"]
    assert client.get("/api/runs").json() == {"runs": []}


@pytest.mark.parametrize("path", ["/", "/index.html", "/static/index.html"])
def test_shell_stamps_identity_and_exact_inline_guard_csp_before_styles(client, path):
    status = client.get("/api/status").json()
    response = client.get(path)
    page = response.text
    inspected = PageInspection(page)
    for key in ("version", "build_id", "instance_id"):
        assert status[key] in page
    assert "__STUDIO_" not in page
    guard = next(script for script in inspected.scripts if script["attrs"].get("id") == "studio-startup")
    assert "src" not in guard["attrs"]
    expected = base64.b64encode(hashlib.sha256(guard["body"].encode()).digest()).decode()
    policy = response.headers["content-security-policy"]
    scripts = next(part.strip() for part in policy.split(";") if part.strip().startswith("script-src "))
    assert "'sha256-" + expected + "'" in scripts
    assert "'unsafe-inline'" not in scripts
    guard_index = next(i for i, (tag, attrs) in enumerate(inspected.elements) if attrs.get("id") == "studio-startup")
    stylesheet_index = next(i for i, (tag, attrs) in enumerate(inspected.elements) if tag == "link" and attrs.get("rel") == "stylesheet")
    assert guard_index < stylesheet_index
    assets = [attrs["src"] for tag, attrs in inspected.elements if tag == "script" and attrs.get("src")]
    assets += [attrs["href"] for tag, attrs in inspected.elements if tag == "link" and attrs.get("rel") == "stylesheet"]
    expected_assets = {
        "/static/field.js", "/static/field_import.js", "/static/field_paper.js",
        "/static/field_activity.js", "/static/field_results.js", "/static/field.css",
        "/static/field_mapping.css", "/static/field_slice.css", "/static/field_slice.js",
        "/static/field_timeline.css", "/static/field_timeline.js",
        "/static/field_queue.css", "/static/field_queue.js",
        "/static/field_benchmark.css", "/static/field_benchmark.js",
    } if path == "/" else {"/static/app.js", "/static/styles.css"}
    assert {urlsplit(url).path for url in assets} == expected_assets
    assert all(parse_qs(urlsplit(url).query).get("v") == [status["build_id"]] for url in assets)


def test_diagnostics_need_no_scripts_stylesheets_or_previous_runs_and_escape_paths(tmp_path):
    workspace = tmp_path / "drafts & author's notes"
    with TestClient(create_app(workspace), base_url="http://127.0.0.1:8765") as client:
        status = client.get("/api/status").json()
        response = client.get("/diagnostics")
        assert response.status_code == 200
        inspected = PageInspection(response.text)
        assert inspected.scripts == []
        assert not any(tag == "link" and attrs.get("rel") == "stylesheet" for tag, attrs in inspected.elements)
        assert "No previous dataset or run is required" in response.text
        for key in ("version", "build_id", "instance_id", "source_directory", "data_directory"):
            assert html.escape(str(status[key])) in response.text
        assert str(workspace.resolve()) not in response.text
        links = [attrs["href"] for tag, attrs in inspected.elements if tag == "a"]
        assert "/api/status" in links
        assert "/?studio_instance=" + status["instance_id"] in links
        assert "session_token" not in response.text
        assert "no-store" in response.headers["cache-control"]
        assert list((workspace / "runs").iterdir()) == []
        assert list((workspace / "datasets").iterdir()) == []


def test_incomplete_checkout_fails_before_creating_workspace(tmp_path, monkeypatch):
    checkout = tmp_path / "incomplete-checkout" / "validation_studio"
    static = checkout / "static"
    static.mkdir(parents=True)
    for name in ("index.html", "app.js", "styles.css"):
        (static / name).write_text("test", encoding="utf-8")
    monkeypatch.setattr(service, "__file__", str(checkout / "server.py"))
    workspace = tmp_path / "untouched-workspace"
    with pytest.raises(RuntimeError, match="checkout is incomplete.*startup.js"):
        create_app(workspace)
    assert not workspace.exists()


