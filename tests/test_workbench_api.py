"""Persistent workbench API, source selection and compatible stage controls."""
from copy import deepcopy
from contextlib import nullcontext
import io
from pathlib import Path
import shutil
import threading
import time
import zipfile

from fastapi.testclient import TestClient
import pytest

from validation_studio import workbench
from validation_studio.overnight import run_lock
from validation_studio.runtime import digest, read_json, write_json
from validation_studio.server import create_app
from test_workbench import source


class Process:
    calls = []
    def __init__(self, command, **kwargs):
        self.command, self.returncode = command, None
        self.calls.append(self)
    def poll(self):
        return self.returncode
    def terminate(self):
        self.returncode = -15
    def kill(self):
        self.returncode = -9
    def wait(self, timeout=None):
        if self.returncode is None:
            self.returncode = 0
        return self.returncode


@pytest.fixture
def app_setup(source, tmp_path, monkeypatch):
    path, dataset = source
    root = tmp_path / "workspace"
    folder = root / "datasets" / dataset["id"]
    folder.mkdir(parents=True)
    shutil.copyfile(path, folder / "input.csv")
    dataset.update(created_at="2026-12-12T00:00:00Z", bytes=path.stat().st_size)
    write_json(folder / "dataset.json", dataset)
    monkeypatch.setattr("validation_studio.server.subprocess.Popen", Process)
    Process.calls = []
    return root, dataset


def connect(root):
    return TestClient(create_app(root), base_url="http://127.0.0.1")


def wait_ready(client):
    for _ in range(500):
        value = client.get("/api/workbench").json()
        preparation = value.get("preparation")
        if preparation and preparation["status"] not in {"queued", "running"}:
            assert preparation["status"] == "completed", preparation
            return value
        time.sleep(.01)
    pytest.fail("Preparation did not complete")


def token(client):
    client.headers["X-Studio-Token"] = client.get("/api/bootstrap").json()["session_token"]


def test_selected_data_start_is_async_idempotent_and_single_worker(app_setup):
    root, dataset = app_setup
    with connect(root) as client:
        token(client)
        initial = client.get("/api/workbench").json()
        assert len(initial["catalog"]) == len(workbench.CATALOG)
        assert not {"no-vedba", "axes-only"} & {s["id"] for s in initial["catalog"]}
        assert initial["defaults"]["auto_cv"] is True
        assert dataset["id"] in [x["id"] for x in initial["datasets"]]
        settings = {"dataset_id": dataset["id"], "request_id": "one-click-1"}
        started = client.post("/api/workbench/start", json=settings)
        assert started.status_code == 200 and "preparation" in started.json()
        overview = wait_ready(client)
        run = overview["run"]
        assert run["kind"] == "workbench" and run["controls"]["auto_cv"] is True
        assert len(Process.calls) == 1
        assert client.post("/api/workbench/start", json=settings).status_code == 200
        assert wait_ready(client)["run"]["id"] == run["id"]
        assert len(Process.calls) == 1
        settings.update(fresh_run=True, request_id="explicit-rerun-2", parent_run_id=run["id"])
        assert client.post("/api/workbench/start", json=settings).status_code == 200
        rerun = wait_ready(client)["run"]
        assert rerun["id"] != run["id"] and rerun["plan"]["parent_run_id"] == run["id"]
        assert rerun["status"] == "queued" and len(Process.calls) == 1
        assert (root / "runs" / run["id"] / "request.json").is_file()


def test_phase_controls_are_audited_without_rewriting_running_results(app_setup):
    root, dataset = app_setup
    with connect(root) as client:
        token(client)
        client.post("/api/workbench/start", json={"dataset_id": dataset["id"]})
        run = wait_ready(client)["run"]
        path = root / "runs" / run["id"]
        before = (path / "request.json").read_bytes()
        response = client.post(f"/api/runs/{run['id']}/workbench-control", json={"action": "pause", "stage_id": "motion", "phase": "cv"})
        assert response.status_code == 200
        value = response.json()
        assert value["controls"]["stages"]["motion"]["cv"] == "pause"
        assert value["status"] == "running"
        assert (path / "request.json").read_bytes() == before
        response = client.post(f"/api/runs/{run['id']}/workbench-control", json={"action": "decision", "stage_id": "motion", "decision": "inconclusive", "note": "Need more running bouts."})
        assert response.status_code == 200
        assert len(response.json()["controls"]["history"]) == 2
        assert not (path / "artifacts/workbench/index.html").exists()
        assert client.post(f"/api/runs/{run['id']}/workbench-control", json={"action": "resume", "stage_id": "unknown", "phase": "cv"}).status_code == 422


@pytest.mark.parametrize("status", ["completed", "paused"])
def test_idle_decision_refreshes_html_and_download_without_rewriting_results(app_setup, status):
    root, dataset = app_setup
    with connect(root) as client:
        token(client)
        client.post("/api/workbench/start", json={"dataset_id": dataset["id"]})
        run = wait_ready(client)["run"]
        directory = root / "runs" / run["id"]
        Process.calls[0].returncode = 0
        state = read_json(directory / "status.json")
        state["status"] = status
        write_json(directory / "status.json", state)
        result = {"kind": "workbench", "plan_id": run["plan"]["plan_id"], "status": status,
            "stages": deepcopy(run["plan"]["stages"]), "controls": run["controls"],
            "comparison_specs": run["plan"]["comparisons"]}
        # Refresh must not resurrect old links attached to refused evidence.
        result["stages"][0]["cv"].update(integrity_failure=True, verified=False,
            partial_report_html="refused-evidence.html", report_html="refused-evidence.html")
        write_json(directory / "result.json", result)
        before = (directory / "result.json").read_bytes()
        notes = "Anna and I will inspect Running bouts before accepting this direction."
        # A paused worker may still hold its final-save lock briefly. Controls
        # remain accepted, while derived refresh waits until that lock is free.
        with run_lock(directory) if status == "paused" else nullcontext():
            response = client.post(f"/api/runs/{run['id']}/workbench-control", json={"action": "decision",
                "stage_id": "motion", "decision": "inconclusive", "note": notes})
            if status == "paused":
                assert not (directory / "artifacts/workbench/index.html").exists()
        assert response.status_code == 200
        assert response.json()["status"] == status and len(Process.calls) == 1
        assert (directory / "result.json").read_bytes() == before
        archive = client.get(f"/api/runs/{run['id']}/download")
        assert archive.status_code == 200
        html = (directory / "artifacts/workbench/index.html").read_text()
        assert notes in html and "refused-evidence.html" not in html
        with zipfile.ZipFile(io.BytesIO(archive.content)) as saved:
            page = next(name for name in saved.namelist() if name.endswith("workbench/index.html"))
            assert notes in saved.read(page).decode()
            decisions = next(name for name in saved.namelist() if name.endswith("workbench_decisions.json"))
            assert notes in saved.read(decisions).decode()
        page = directory / "artifacts/workbench/index.html"
        modified = page.stat().st_mtime_ns
        client.get(f"/api/runs/{run['id']}")
        assert page.stat().st_mtime_ns == modified


def test_manual_cv_queues_idle_phase_and_preserves_previous_reports(app_setup):
    root, dataset = app_setup
    with connect(root) as client:
        token(client)
        client.post("/api/workbench/start", json={"dataset_id": dataset["id"], "auto_cv": False})
        run = wait_ready(client)["run"]
        directory = root / "runs" / run["id"]
        Process.calls[0].returncode = 0
        state = read_json(directory / "status.json")
        state["status"] = "paused"
        write_json(directory / "status.json", state)
        response = client.post(f"/api/runs/{run['id']}/workbench-control", json={"action": "queue_cv", "stage_id": "gait"})
        assert response.status_code == 200
        assert response.json()["controls"]["stages"]["gait"]["cv_requested"] is True
        assert len(Process.calls) == 2


def test_bad_options_and_unauthenticated_mutations_are_rejected(app_setup):
    root, dataset = app_setup
    with connect(root) as client:
        assert client.post("/api/workbench/start", json={"dataset_id": dataset["id"]}).status_code == 403
        token(client)
        for payload in ({"trials": 0}, {"threads": True}, {"experiment_ids": []}, {"unknown": True}, {"auto_cv": "true"}):
            response = client.post("/api/workbench/start", json={"dataset_id": dataset["id"], **payload})
            assert response.status_code == 422, response.text
        assert not Process.calls


def test_report_can_embed_only_from_same_origin(app_setup):
    root, dataset = app_setup
    directory = root / "runs" / ("b" * 32)
    (directory / "artifacts/screening/local").mkdir(parents=True)
    (directory / "artifacts/screening/local/index.html").write_text("<!doctype html><h1>Saved screen</h1>")
    write_json(directory / "status.json", {"id": directory.name, "kind": "workbench", "status": "paused"})
    with connect(root) as client:
        response = client.get(f"/api/runs/{directory.name}/view/screening/local/index.html")
        assert response.status_code == 200
        assert "frame-ancestors 'self'" in response.headers["content-security-policy"]
        assert "frame-ancestors 'none'" in client.get("/api/status").headers["content-security-policy"]
