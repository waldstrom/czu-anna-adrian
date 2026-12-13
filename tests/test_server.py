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
    additional = browser.get("/additional-review.html")
    assert additional.status_code == 200
    assert "sha256-" in additional.headers["content-security-policy"]
    assert "unsafe-inline" not in additional.headers["content-security-policy"].split("style-src")[0]
    assert browser.post("/api/demo", headers={"X-Studio-Token": "wrong"}).status_code == 403
    assert browser.post("/api/demo", headers={"Origin": "https://unrelated.example"}).status_code == 403
    assert browser.get("/api/bootstrap", headers={"Host": "unrelated.example"}).status_code == 403
    assert browser.get("/api/runs/invalid/files/input.csv").status_code == 404


def test_author_metadata_and_campaign_launch_gate(client):
    browser, bootstrap = client
    dataset, config = demo_config(client)
    endpoint = f"/api/datasets/{dataset['id']}"
    template = browser.get("/api/templates/annotation_metadata.csv")
    assert template.status_code == 200
    assert template.text.startswith("record_type,animal_id")
    assert browser.get("/api/templates/arbitrary.csv").status_code == 404
    assert browser.get(endpoint + "/metadata").json()["validation"]["annotation_rows"] == 0
    records = {"animal_csv": "animal_id,site_id\n001,site-A\nNA,site-B\n",
               "annotation_csv": "record_type,animal_id,video_id,video_duration_hours,video_duration_unit\nrecording_summary,001,v1,2,camera_hours\n"}
    saved = browser.post(endpoint + "/metadata", json=records)
    assert saved.status_code == 200, saved.text
    assert [a["animal_id"] for a in saved.json()["animals"]] == ["001", "NA"]
    assert browser.get(endpoint + "/metadata").json()["animal_csv"] == records["animal_csv"]
    invalid = browser.post(endpoint + "/metadata", json={"animal_csv": "site_id\nA\n"})
    assert invalid.status_code == 422
    assert browser.get(endpoint + "/metadata").json()["animal_csv"] == records["animal_csv"]
    config["input_stage"] = "preprocessed"
    plan = {"temporal_windows": [], "acquisition_hz": [5], "feature_sets": [],
            "pose_addition": False, "other_policies": [], "temporal_holdout": False}
    preview = browser.post(endpoint + "/campaign-plan", json={"config": config, "plan": plan})
    assert preview.status_code == 200, preview.text
    assert preview.json()["ok"] and not preview.json()["can_run"]
    blocked = browser.post("/api/runs", json={"dataset_id": dataset["id"], "config": config, "campaign": plan})
    assert blocked.status_code == 422, blocked.text
    assert browser.get("/api/runs").json() == {"runs": []}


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
    assert len(state["result"]["additional_reviewer_readiness"]) == 22
    assert all(item["decision"] == "pending" for item in state["result"]["additional_reviewer_readiness"])
    # Completion must include the manuscript artifacts, not race their export.
    assert state["result"]["manuscript"]["status"] == "available", state["result"].get("manuscript")
    manuscript_endpoint = f"/api/runs/{run['id']}/manuscript"
    manuscript_response = browser.get(manuscript_endpoint)
    assert manuscript_response.status_code == 200, manuscript_response.text
    manuscript = manuscript_response.json()
    assert len(manuscript["review"]["comments"]) == 54
    assert len(manuscript["review"]["edits"]) == 58
    assert len(manuscript["review"]["run_paragraphs"]) == 10
    fingerprint = manuscript["source_fingerprint"]
    custom_text = "SYNTHETIC CHECK: reviewed wording <script>literal text</script>."
    decisions = manuscript["decisions"]
    decisions["RP01"] = {"status": "accepted", "text": custom_text, "notes": "Editorial integration check."}
    save_payload = {"source_fingerprint": fingerprint, "revision": manuscript["revision"],
        "selection": manuscript["selection"], "decisions": decisions}
    saved = browser.post(manuscript_endpoint, json=save_payload)
    assert saved.status_code == 200, saved.text
    assert saved.json()["revision"] == 1
    assert browser.post(manuscript_endpoint, json=save_payload).status_code == 409
    assert browser.post(manuscript_endpoint, json={**save_payload, "revision": 1, "source_fingerprint": "0" * 64}).status_code == 409
    manuscript_json = browser.get(manuscript_endpoint + "/export?format=json")
    assert manuscript_json.status_code == 200, manuscript_json.text
    assert manuscript_json.json()["decisions"]["RP01"]["text"] == custom_text
    manuscript_md = browser.get(manuscript_endpoint + "/export?format=md")
    assert manuscript_md.status_code == 200 and custom_text in manuscript_md.text
    manuscript_html = browser.get(manuscript_endpoint + "/export?format=html")
    assert manuscript_html.status_code == 200
    assert "&lt;script&gt;literal text&lt;/script&gt;" in manuscript_html.text
    assert "<script>literal text</script>" not in manuscript_html.text
    publication = state["result"]["publication"]
    assert publication["demo"] is True
    assert len(publication["figures"]) >= 18
    tables = {item["id"]: item for item in publication["tables"]}
    assert all(tables[key]["status"] == "generated" for key in ["ST22", "ST23", "ST24"])
    confusion = next(f for f in publication["figures"] if f["id"] == "F04")
    assert set(confusion["files"]) == {"png", "svg", "pdf"}
    inline = browser.get(f"/api/runs/{run['id']}/view/{publication['report_html']}")
    assert inline.status_code == 200
    assert "SYNTHETIC DEMONSTRATION" in inline.text
    assert "attachment" not in inline.headers.get("content-disposition", "")
    assert browser.get(f"/api/runs/{run['id']}/view/%2e%2e%2frequest.json").status_code == 404
    linked_table = browser.get(f"/api/runs/{run['id']}/view/metrics_summary.json")
    assert linked_table.status_code == 200
    assert "attachment" in linked_table.headers.get("content-disposition", "")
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
        assert "artifacts/manuscript/review.json" in archive.namelist()
        assert "artifacts/manuscript/draft.md" in archive.namelist()
        assert "artifacts/manuscript/review.html" in archive.namelist()
        assert custom_text in archive.read("artifacts/manuscript/draft.md").decode()
        assert "&lt;script&gt;literal text&lt;/script&gt;" in archive.read("artifacts/manuscript/review.html").decode()
        saved_decisions = json.loads(archive.read(f"artifacts/manuscript/decisions/{fingerprint}.json"))
        assert saved_decisions["decisions"]["RP01"]["text"] == custom_text
    assert browser.get(f"/api/runs/{run['id']}/files/%2e%2e%2frequest.json").status_code == 404
    assert browser.get(f"/api/runs/{run['id']}/files/metrics_summary.json").status_code == 200
    with_data = browser.get(f"/api/runs/{run['id']}/download?include_data=true")
    with zipfile.ZipFile(io.BytesIO(with_data.content)) as archive:
        assert "input.csv" in archive.namelist()
    # Updating author records must regenerate publication files without touching
    # any fitted predictions, tuning trials or the original model configuration.
    before_predictions = browser.get(f"/api/runs/{run['id']}/files/predictions_oof.csv").content
    before_trials = browser.get(f"/api/runs/{run['id']}/files/tuning_trials.csv").content
    before_config = browser.get(f"/api/runs/{run['id']}/files/config.json").content
    author_csv = "animal_id,site_id\n001,verified-site\nNA,verified-site\n"
    assert browser.post(f"/api/datasets/{dataset['id']}/metadata", json={"animal_csv": author_csv}).status_code == 200
    regenerated = browser.post(f"/api/runs/{run['id']}/report", json={"use_current_metadata": True,
        "study_metadata": {"selection_rules": "Explicitly supplied for the synthetic check."}})
    assert regenerated.status_code == 200, regenerated.text
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        state = browser.get(f"/api/runs/{run['id']}").json()
        if state["status"] not in {"queued", "running"}:
            break
        time.sleep(.2)
    assert state["status"] == "completed", state
    assert state["operation"] == "report"
    assert browser.get(f"/api/runs/{run['id']}/files/predictions_oof.csv").content == before_predictions
    assert browser.get(f"/api/runs/{run['id']}/files/tuning_trials.csv").content == before_trials
    assert browser.get(f"/api/runs/{run['id']}/files/config.json").content == before_config
    assert browser.get(f"/api/runs/{run['id']}/files/author_metadata/animal_metadata.csv").text == author_csv
    metadata = browser.get(f"/api/runs/{run['id']}/files/author_metadata/metadata.json").json()
    assert metadata["study"]["selection_rules"].startswith("Explicitly supplied")
    refreshed = browser.get(manuscript_endpoint)
    assert refreshed.status_code == 200, refreshed.text
    refreshed = refreshed.json()
    assert refreshed["source_fingerprint"] != fingerprint
    assert refreshed["decisions"]["RP01"]["status"] == "pending"
    assert fingerprint in {item["source_fingerprint"] for item in refreshed["history"]}
    history = browser.get(manuscript_endpoint + f"/decisions/{fingerprint}")
    assert history.status_code == 200
    assert history.json()["decisions"]["RP01"]["text"] == custom_text
    # Cancellation must terminate an actual process and preserve an honest state.
    config["tuning"]["trials"] = 20
    next_run = browser.post("/api/runs", json={"dataset_id": dataset["id"], "config": config})
    assert next_run.status_code == 200, next_run.text
    pending = next_run.json()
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

