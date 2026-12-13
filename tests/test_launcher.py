"""The launcher must own its port before startup and never open an old service."""
from __future__ import annotations

import json
from pathlib import Path
import socket
import threading
import time
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit
from urllib.request import ProxyHandler, build_opener

import pytest
import uvicorn

from validation_studio import __main__ as launcher
from validation_studio import server as service


def test_occupied_port_does_not_create_app_open_browser_or_touch_run(tmp_path, monkeypatch, capsys):
    workspace = tmp_path / "workspace"
    status = workspace / "runs" / ("a" * 32) / "status.json"
    status.parent.mkdir(parents=True)
    status.write_text('{"status":"running","id":"' + "a" * 32 + '"}')
    original = status.read_bytes()
    calls = []
    monkeypatch.setattr(service, "create_app", lambda *a, **k: calls.append("app"))
    monkeypatch.setattr(launcher.webbrowser, "open", lambda *a, **k: calls.append("browser"))
    with launcher._reserve_socket("127.0.0.1", 0) as occupied:
        result = launcher.main(["--open", "--port", str(occupied.getsockname()[1]), "--data-dir", str(workspace)])
    assert result == 1
    assert calls == []
    assert status.read_bytes() == original
    assert not (status.parent / "cancel.requested").exists()
    message = capsys.readouterr().err
    assert "already in use" in message
    assert "--port 8766" in message
    assert "No browser was opened" in message


def test_browser_opens_once_only_after_own_server_is_ready(tmp_path, monkeypatch, capsys):
    calls = []
    opened = threading.Event()
    app = SimpleNamespace(state=SimpleNamespace(build_id="test-build", instance_id="test-instance"))
    monkeypatch.setattr(service, "create_app", lambda path: app)

    def open_browser(url):
        calls.append(url)
        opened.set()
        return True

    class ReadyServer:
        def __init__(self, config):
            self.started = False
            self.should_exit = False

        def run(self, sockets):
            assert len(sockets) == 1
            assert sockets[0].getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN) == 1
            assert calls == []
            self.started = True
            assert opened.wait(2), "Browser waiter did not observe this server becoming ready"

    monkeypatch.setattr(uvicorn, "Server", ReadyServer)
    monkeypatch.setattr(launcher.webbrowser, "open", open_browser)
    assert launcher.main(["--host", "localhost", "--port", "0", "--open", "--data-dir", str(tmp_path)]) == 0
    assert len(calls) == 1
    parsed = urlsplit(calls[0])
    assert parsed.hostname == "127.0.0.1"
    assert parsed.port > 0
    assert parsed.path == "/overnight.html"
    assert parse_qs(parsed.query) == {"studio_instance": ["test-instance"]}
    output = capsys.readouterr().out
    assert "Build: test-build" in output
    assert "Instance: test-instance" in output
    assert "Code folder:" in output and str(tmp_path.resolve()) in output


def test_failed_startup_does_not_open_browser_and_releases_socket(tmp_path, monkeypatch):
    calls = []
    addresses = []
    app = SimpleNamespace(state=SimpleNamespace(build_id="test-build", instance_id="failed-instance"))
    monkeypatch.setattr(service, "create_app", lambda path: app)
    monkeypatch.setattr(launcher.webbrowser, "open", lambda url: calls.append(url))

    class FailedServer:
        def __init__(self, config):
            self.started = False
            self.should_exit = False

        def run(self, sockets):
            addresses.append(sockets[0].getsockname())

    monkeypatch.setattr(uvicorn, "Server", FailedServer)
    assert launcher.main(["--port", "0", "--open", "--data-dir", str(tmp_path)]) == 1
    assert calls == []
    with launcher._reserve_socket(addresses[0][0], addresses[0][1]):
        pass


def test_ipv6_listener_has_bracketed_owned_url():
    try:
        listener = launcher._reserve_socket("::1", 0)
    except OSError as exc:
        pytest.skip(f"IPv6 loopback is unavailable in this test environment: {exc}")
    with listener:
        assert listener.family == socket.AF_INET6
        assert launcher._base_url(listener) == f"http://[::1]:{listener.getsockname()[1]}"


def test_real_server_opens_empty_workspace_without_any_model_run(tmp_path, monkeypatch):
    workspace = tmp_path / "new-workspace"
    assert not workspace.exists()
    real_server = uvicorn.Server
    captured = {}
    initialized = threading.Event()
    browser_calls = []
    results = []
    failures = []

    def capture_server(config):
        value = real_server(config)
        captured.update(server=value, port=config.port)
        initialized.set()
        return value

    def launch():
        try:
            results.append(launcher.main(["--port", "0", "--data-dir", str(workspace)]))
        except BaseException as exc:
            failures.append(exc)

    monkeypatch.setattr(uvicorn, "Server", capture_server)
    monkeypatch.setattr(launcher.webbrowser, "open", lambda url: browser_calls.append(url))
    thread = threading.Thread(target=launch, daemon=True)
    thread.start()
    try:
        assert initialized.wait(15), "Fresh application did not reach server initialization"
        deadline = time.monotonic() + 10
        while not captured["server"].started and time.monotonic() < deadline:
            time.sleep(.02)
        assert captured["server"].started
        opener = build_opener(ProxyHandler({}))
        base = f"http://127.0.0.1:{captured['port']}"
        with opener.open(base + "/", timeout=3) as response:
            assert response.status == 200
            assert b"validation" in response.read().lower()
        with opener.open(base + "/api/bootstrap", timeout=3) as response:
            packet = json.load(response)
            assert packet["session_token"]
            assert packet["config"]["models"]
        with opener.open(base + "/api/runs", timeout=3) as response:
            assert json.load(response) == {"runs": []}
        assert list((workspace / "datasets").iterdir()) == []
        assert list((workspace / "runs").iterdir()) == []
    finally:
        if "server" in captured:
            captured["server"].should_exit = True
        thread.join(timeout=5)
    assert not thread.is_alive()
    assert failures == []
    assert results == [0]
    assert browser_calls == []


