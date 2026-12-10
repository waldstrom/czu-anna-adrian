"""Integration checks for the local service, including real worker execution."""
from __future__ import annotations

import io
import json
from pathlib import Path
import time
import zipfile

from fastapi.testclient import TestClient
import pytest

from validation_studio.server import create_app


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path), base_url="http://127.0.0.1") as browser:
        bootstrap = browser.get("/api/bootstrap").json()
        browser.headers["X-Studio-Token"] = bootstrap["session_token"]
        yield browser, bootstrap


def demo_config(client):
    browser, bootstrap = client
    dataset = browser.post("/api/demo").json()
    config = bootstrap["config"]
    config["columns"] = dataset["inspection"]["suggested_mapping"]
    config["input_stage"] = "raw"
    config["models"] = ["random_forest"]
    config["tuning"].update(trials=1, threads=1)
    config["validation"].update(inner_splits=2, n_splits=2, strategy="stratified_group")
    config["uncertainty"]["bootstrap_repeats"] = 5
    return dataset, config


def test_csv_upload_and_group_audit(client):
    browser, bootstrap = client
    dataset, config = demo_config(client)
    assert dataset["demo"]
    assert dataset["inspection"]["preview"][0]["animal_id"] == "001"
    audit = browser.post(f"/api/datasets/{dataset['id']}/audit", json={"config": config}).json()
    assert audit["ok"]
    assert {a["animal_id"] for a in audit["animals"]} == {"001", "002", "deer-C", "deer-D", "deer-E", "deer-F", "NA"}
    splits = browser.post(f"/api/datasets/{dataset['id']}/splits", json={"config": config}).json()
    assert splits["ok"]
    assert all(not set(f["train_animals"]) & set(f["test_animals"]) for f in splits["folds"])
    config["expected_animals"] = 8
    blocked = browser.post("/api/runs", json={"dataset_id": dataset["id"], "config": config})
    assert blocked.status_code == 422
    assert browser.get("/api/runs").json() == {"runs": []}
    assert browser.post("/api/datasets", files={"file": ("empty.csv", b"", "text/csv")}).status_code == 422
    assert browser.post("/api/datasets", files={"file": ("bad.exe", b"abc", "application/octet-stream")}).status_code == 422


def test_local_session_and_artifact_boundaries(client):
    browser, bootstrap = client
    assert browser.get("/").status_code == 200
    assert browser.get("/static/styles.css").status_code == 200
    review = browser.get("/revision-review.html")
    assert review.status_code == 200
    assert "sha256-" in review.headers["content-security-policy"]
    assert browser.post("/api/demo", headers={"X-Studio-Token": "wrong"}).status_code == 403
    assert browser.post("/api/demo", headers={"Origin": "https://unrelated.example"}).status_code == 403
    assert browser.get("/api/bootstrap", headers={"Host": "unrelated.example"}).status_code == 403
    assert browser.get("/api/runs/invalid/files/input.csv").status_code == 404


def test_real_worker_export_and_cancel(client):
    browser, bootstrap = client
    dataset, config = demo_config(client)
    response = browser.post("/api/runs", json={"dataset_id": dataset["id"], "config": config})
    assert response.status_code == 200, response.text
    run = response.json()
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        state = browser.get(f"/api/runs/{run['id']}").json()
        if state["status"] not in {"queued", "running"}:
            break
        time.sleep(.2)
    assert state["status"] == "completed", state
    assert state["result"]["demo"] is True
    assert state["result"]["models"]["random_forest"]["pooled"]["n_windows"] > 0
    assert len(state["result"]["reviewer_readiness"]) == 32
    assert all(item["decision"] == "pending" for item in state["result"]["reviewer_readiness"])
    report = browser.get(f"/api/runs/{run['id']}/download")
    assert report.status_code == 200
    with zipfile.ZipFile(io.BytesIO(report.content)) as archive:
        assert "input.csv" not in archive.namelist()
        assert "artifacts/predictions_oof.csv" in archive.namelist()
        assert json.loads(archive.read("status.json"))["status"] == "completed"
        assert json.loads(archive.read("artifacts/dataset_provenance.json"))["demo"] is True
        assert json.loads(archive.read("artifacts/report.json"))["demo"] is True
        assert "SYNTHETIC" in archive.read("artifacts/data_source_notice.txt").decode()
        assert "validation_studio/engine.py" in json.loads(archive.read("artifacts/software_manifest.json"))["files"]
    assert browser.get(f"/api/runs/{run['id']}/files/%2e%2e%2frequest.json").status_code == 404
    assert browser.get(f"/api/runs/{run['id']}/files/metrics_summary.json").status_code == 200
    with_data = browser.get(f"/api/runs/{run['id']}/download?include_data=true")
    with zipfile.ZipFile(io.BytesIO(with_data.content)) as archive:
        assert "input.csv" in archive.namelist()
    # Cancellation must terminate an actual process and preserve an honest state.
    config["tuning"]["trials"] = 20
    pending = browser.post("/api/runs", json={"dataset_id": dataset["id"], "config": config}).json()
    cancelled = browser.post(f"/api/runs/{pending['id']}/cancel")
    assert cancelled.status_code == 200
    assert cancelled.json()["status"] == "cancelled"
    assert browser.get(f"/api/runs/{pending['id']}").json()["result"] is None


def test_interrupted_run_is_not_resumed_or_completed(tmp_path):
    from validation_studio.runtime import write_json
    run_id = "a" * 32
    write_json(tmp_path / "runs" / run_id / "status.json", {"id": run_id, "status": "running"})
    with TestClient(create_app(tmp_path), base_url="http://127.0.0.1") as browser:
        state = browser.get(f"/api/runs/{run_id}").json()
        assert state["status"] == "interrupted"
        assert state["result"] is None
        assert (tmp_path / "runs" / run_id / "cancel.requested").exists()
