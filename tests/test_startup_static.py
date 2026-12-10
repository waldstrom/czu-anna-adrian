"""Bundled UI assets must execute independently of Windows MIME registrations."""
from __future__ import annotations

import mimetypes

import pytest
from fastapi.testclient import TestClient

from validation_studio.server import create_app


RESOURCES = {
    "/": "text/html",
    "/index.html": "text/html",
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


@pytest.mark.parametrize("path", ["/", "/static/startup.js", "/static/app.js", "/static/styles.css", "/revision-review.html", "/additional-review.html"])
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

