"""Check what a local Deer Studio session can access and what it exposes."""
from __future__ import annotations

import base64
import hashlib
import re
import shutil

from fastapi.testclient import TestClient
import pytest

from deer_studio import __version__, server


@pytest.fixture
def client(tmp_path):
    with TestClient(server.create_app(tmp_path), base_url="http://127.0.0.1") as browser:
        yield browser


def test_only_one_workspace_and_api(client, tmp_path):
    assert {item.name for item in tmp_path.iterdir()} == {"field"}
    assert client.get("/api/field/history").json() == {"jobs": [], "sources": []}
    assert client.get("/api/field/benchmark").json()["status"] == "idle"
    for route in ("/index.html", "/static/index.html", "/overnight.html", "/static/app.js",
                  "/static/workbench.js", "/api/runs", "/api/datasets", "/api/workbench", "/api/overnight",
                  "/api/revision-lab", "/openapi.json", "/docs"):
        assert client.get(route).status_code == 404, route


def test_session_identity_and_diagnostics(client):
    boot = client.get("/api/bootstrap").json()
    status = client.get("/api/status")
    identity = status.json()
    diagnostics = client.get("/diagnostics")
    assert identity["application"] == "Deer Studio"
    assert identity["version"] == __version__
    assert identity["ready"]
    assert boot["session_token"] and boot["session_token"] not in status.text + diagnostics.text
    assert set(boot) == {"service", "session_token"}
    for key in ("instance_id", "version", "build_id"):
        assert identity[key] == boot["service"][key]
        assert identity[key] in diagnostics.text
    assert client.get("/").headers["X-Studio-Build"] == identity["build_id"]
    assert status.headers["Cache-Control"] == "no-store"


def test_browser_security_and_session_expiration(client, tmp_path):
    token = client.get("/api/bootstrap").json()["session_token"]
    endpoint = "/api/field/benchmark/stop"
    assert client.get("/api/bootstrap", headers={"host": "unrelated.example"}).status_code == 403
    assert client.post(endpoint).status_code == 403
    client.headers["X-Studio-Token"] = token
    assert client.post(endpoint, headers={"origin": "https://unrelated.example"}).status_code == 403
    assert client.post(endpoint, headers={"origin": "http://127.0.0.1"}).status_code == 200
    with TestClient(server.create_app(tmp_path / "separate"), base_url="http://localhost") as other:
        assert other.get("/", headers={"host": "[::1]:8765"}).status_code == 200
        assert other.post(endpoint, headers={"X-Studio-Token": token}).status_code == 403


def test_all_interface_files_served_with_current_hash_and_mime(client):
    identity = client.get("/api/status").json()
    home = client.get("/")
    assert "__STUDIO_" not in home.text and identity["instance_id"] in home.text
    assert identity["build_id"] in home.text
    assert "Deer Studio" in home.text
    script = re.search(r'<script id="studio-startup">([\s\S]+?)</script>', home.text).group(1)
    signature = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    policy = home.headers["Content-Security-Policy"]
    assert f"'sha256-{signature}'" in policy and "frame-ancestors 'none'" in policy
    assert "'unsafe-inline'" not in policy.split("style-src")[0]
    assert {"field.js", "field.css", "field_slice_worker.js", "landscape.svg",
            "field_paper.js", "field_importance.js"} <= set(identity["assets"])
    assert f'/static/field_importance.js?v={identity["build_id"]}' in home.text
    for name, asset in identity["assets"].items():
        response = client.get("/static/" + name)
        assert response.status_code == 200
        assert response.headers["Cache-Control"] == "no-store"
        assert response.headers["X-Content-Type-Options"] == "nosniff"
        assert response.headers["Content-Type"].split(";")[0] == asset["media_type"]
        if name == "field.html":
            assert response.content == home.content
        else:
            assert len(response.content) == asset["bytes"]
            assert hashlib.sha256(response.content).hexdigest() == asset["sha256"]


def test_stale_or_incomplete_installation(tmp_path, monkeypatch):
    static = tmp_path / "static"
    shutil.copytree(server.STATIC, static)
    monkeypatch.setattr(server, "STATIC", static)
    (static / "old.html").write_text("obsolete", encoding="utf-8")
    with TestClient(server.create_app(tmp_path / "data"), base_url="http://localhost") as browser:
        assert browser.get("/static/old.html").status_code == 404
        assert browser.get("/old.html").status_code == 404
    (static / "field.js").unlink()
    with pytest.raises(RuntimeError, match="field.js"):
        server.create_app(tmp_path / "data")
