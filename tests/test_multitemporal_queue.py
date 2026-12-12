"""Dependency gating and matched evidence for the optional temporal test."""
from copy import deepcopy
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from validation_studio import multitemporal as mt
from validation_studio.engine import default_config
from validation_studio.metrics import evaluate
from validation_studio.overnight import initialize_run as initialize_parent
from validation_studio.runtime import digest, read_json, write_json


@pytest.fixture
def parent(tmp_path, monkeypatch):
    monkeypatch.setattr(mt, "analysis_identity", lambda: {"source": "current-child-code", "protocol": mt.PROTOCOL_VERSION})
    source = tmp_path / "study.csv"
    source.write_text("animal,value\nDT1,1\n")
    config = default_config()
    config.update(timestamp_policy="uniform_within_second", expected_animals=7)
    stages = [{"id": name, "status": "pending", "config": deepcopy(config)} for name in ("primary", "last-optional")]
    plan = {"ok": True, "plan_id": "old-parent-plan", "config": config, "stages": stages,
            "source": {"sha256": digest(source), "filename": source.name},
            "audit_summary": {"modelled_classes": sorted(mt.STUDY_CLASSES), "animals": 7},
            "analysis_identity": {"source": "OLDER-CODE-IS-ALLOWED"}, "assumptions": []}
    folder = tmp_path / "runs" / ("a" * 32)
    initialize_parent(folder, source, {"id": "d"*32, "filename": source.name, "sha256": digest(source), "demo": True}, plan)
    finish_parent(folder, status="paused")
    return folder, source


def finish_parent(folder, status="completed", unfinished=False):
    state = read_json(folder / "status.json")
    state["status"] = status
    write_json(folder / "status.json", state)
    request = read_json(folder / "request.json")
    stages = deepcopy(request["plan"]["stages"])
    for stage in stages:
        stage["status"] = "completed"
    if unfinished:
        stages[-1]["status"] = "failed"
    write_json(folder / "result.json", {"kind": "overnight", "status": status,
        "plan_id": request["plan"]["plan_id"], "stages": stages})


def child_of(parent):
    folder, _ = parent
    child = folder.parent / ("b" * 32)
    mt.initialize_run(child, folder)
    return child


def test_fixed_child_pair_accepts_old_parent_code_without_mutating_it(parent):
    folder, _ = parent
    before = {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    child = child_of(parent)
    request = read_json(child / "request.json")
    a, b = [deepcopy(s["config"]) for s in request["plan"]["stages"]]
    assert a["features"].pop("multitemporal") == "off"
    assert b["features"].pop("multitemporal") == "context_v1"
    assert a == b
    assert a["validation"]["n_splits"] == 7
    assert a["validation"]["inner_splits"] == 3
    assert a["tuning"]["trials"] == 20
    assert a["tuning"]["metric"] == "macro_f1"
    assert a["models"] == ["xgboost"]
    assert a["other_policy"] == "exclude"
    assert request["plan"]["workload"]["model_fits"] == 854
    assert mt.verify_request(child)
    assert {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("status", ["queued", "running", "paused", "failed", "interrupted", "cancelled", "needs_attention"])
def test_child_waits_through_every_incomplete_parent_state(parent, status):
    child = child_of(parent)
    finish_parent(parent[0], status=status)
    assert mt.dependency_state(child)["status"] == "waiting"
    with pytest.raises(ValueError, match="Waiting for every"):
        mt.verify_request(child, require_parent=True)


def test_parent_completed_marker_alone_does_not_release_optional_stage(parent):
    child = child_of(parent)
    finish_parent(parent[0], unfinished=True)
    assert not mt.dependency_state(child)["ready"]
    finish_parent(parent[0])
    assert mt.dependency_state(child)["ready"]
    record = read_json(parent[0] / "request.json")
    record["plan"]["stages"][0]["config"]["features"]["window_seconds"] = 99
    write_json(parent[0] / "request.json", record)
    assert mt.dependency_state(child)["status"] == "blocked"


def test_child_resume_refuses_changed_data_code_or_frozen_config(parent, monkeypatch):
    child = child_of(parent)
    original = parent[1].read_bytes()
    parent[1].write_text("changed")
    with pytest.raises(ValueError, match="CSV changed"):
        mt.verify_request(child)
    parent[1].write_bytes(original)
    original_identity = mt.analysis_identity
    monkeypatch.setattr(mt, "analysis_identity", lambda: {"source": "changed"})
    with pytest.raises(ValueError, match="code or numerical"):
        mt.verify_request(child)
    monkeypatch.setattr(mt, "analysis_identity", original_identity)
    request = read_json(child / "request.json")
    request["config"]["tuning"]["trials"] = 1
    write_json(child / "request.json", request)
    with pytest.raises(ValueError, match="plan changed"):
        mt.verify_request(child)


def test_custom_or_unverified_ethogram_cannot_enter_fixed_seven_class_test(parent):
    directory, _ = parent
    record = read_json(directory / "request.json")
    record["plan"]["audit_summary"]["modelled_classes"] = ["Active", "Inactive"]
    write_json(directory / "request.json", record)
    with pytest.raises(ValueError, match="seven study behaviors"):
        mt.build_plan(directory)


@pytest.fixture
def fitted_child(parent, monkeypatch):
    child = child_of(parent)
    finish_parent(parent[0])
    calls = []
    labels = ["Foraging", "Resting", "Running", "Sleeping", "Trotting", "Vigilance", "Walking"]
    def fit(path, config, output, progress=None, **kwargs):
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        calls.append(output.name)
        assert config["tuning"]["trials"] == 20
        if progress:
            progress({"stage": "features", "completed": 0, "total": 7})
        rows = []
        for animal in range(7):
            for i, label in enumerate(labels):
                rows.append({"animal_id": f"DT{animal+1}", "session_id": "s", "fold": animal+1,
                    "raw_start_row": animal*100+i*10, "raw_end_row": animal*100+i*10+9,
                    "window_start_ns": i*10**9, "window_end_ns": (i+1)*10**9,
                    "label": label, "prediction": labels[(i+1)%7] if output.name=="context-1s" else label,
                    "model": "xgboost", "context_3s_seconds": 3., "context_10s_seconds": 7., "context_30s_seconds": 7.})
        table = pd.DataFrame(rows)
        evidence = output / "predictions_oof.csv"
        table.to_csv(evidence, index=False)
        pooled = evaluate(table.label, table.prediction, None, labels)
        per_animal = [{"animal_id": animal, **evaluate(group.label, group.prediction, None, labels)}
                      for animal, group in table.groupby("animal_id")]
        result = {"status": "completed", "summary": {"input_sha256": digest(path)},
            "folds": [{"fold": i, "train_row_hash": f"train-{i}", "test_row_hash": f"test-{i}"} for i in range(1,8)],
            "metrics": {"xgboost": {"pooled": pooled, "per_animal": per_animal}},
            "artifacts": [{"filename": evidence.name, "sha256": digest(evidence)}]}
        return result
    def publish(result, config, out, request, metadata):
        (out / "publication.html").write_text("<h1>Synthetic stage</h1>")
        return {**result, "publication": {"report_html": "publication.html"}}
    monkeypatch.setattr("validation_studio.engine.run_validation", fit)
    monkeypatch.setattr("validation_studio.worker.publish_single", publish)
    # Preserve real matching/statistics but keep this orchestration fixture fast.
    from validation_studio import metrics
    original_compare = metrics.paired_comparison
    monkeypatch.setattr(metrics, "paired_comparison", lambda *args, **kwargs: original_compare(*args, **{**kwargs, "repeats": 3}))
    return child, calls, fit, publish


def test_worse_context_is_reported_and_matching_and_coverage_exported(fitted_child):
    child, calls, _, _ = fitted_child
    assert mt.execute(child) == 0
    result = read_json(child / "result.json")
    assert calls == ["local-1s", "context-1s"]
    assert result["matching"]["matched_windows"] == 49
    assert result["matching"]["comparison"]["pooled_difference"]["accuracy"] == -1
    packet = child / "artifacts" / "temporal_context"
    assert "-100.00" in (packet / "manuscript_draft.md").read_text()
    assert "SYNTHETIC DEMONSTRATION" in (packet / "index.html").read_text()
    coverage = pd.read_csv(packet / "context_coverage.csv")
    assert len(coverage) == 7*7*3
    assert coverage.loc[coverage.requested_context_seconds==30, "clipped_fraction"].eq(1).all()


def test_pause_and_report_retry_preserve_completed_fits(fitted_child, monkeypatch):
    child, calls, _, publish = fitted_child
    def pause_after_reference(result, config, out, *args):
        rendered = publish(result, config, out, *args)
        if out.name == "local-1s":
            (child / "pause.requested").touch()
        return rendered
    monkeypatch.setattr("validation_studio.worker.publish_single", pause_after_reference)
    assert mt.execute(child) == 2
    assert read_json(child / "status.json")["status"] == "paused"
    assert calls == ["local-1s"]
    draft = (child / "artifacts/temporal_context/manuscript_draft.md").read_text()
    assert "Partial report" in draft
    assert "Both analysis stages are complete" not in draft
    (child / "pause.requested").unlink()
    monkeypatch.setattr("validation_studio.worker.publish_single", lambda *args: (_ for _ in ()).throw(RuntimeError("Renderer failure")))
    assert mt.execute(child) == 2
    assert calls == ["local-1s", "context-1s"]
    monkeypatch.setattr("validation_studio.worker.publish_single", publish)
    assert mt.execute(child) == 0
    assert calls == ["local-1s", "context-1s"]


def test_changed_centers_withhold_paired_claim(fitted_child, monkeypatch):
    child, _, fit, _ = fitted_child
    def altered(path, config, out, **kwargs):
        result = fit(path, config, out, **kwargs)
        if Path(out).name == "context-1s":
            file = Path(out) / "predictions_oof.csv"
            table = pd.read_csv(file)
            table.loc[0, "window_start_ns"] += 1
            table.to_csv(file, index=False)
            result["artifacts"][0]["sha256"] = digest(file)
        return result
    monkeypatch.setattr("validation_studio.engine.run_validation", altered)
    assert mt.execute(child) == 2
    result = read_json(child / "result.json")
    assert result["matching"]["status"] == "unavailable"
    assert "comparison" not in result["matching"]


def test_corrupt_completed_evidence_is_never_silently_refitted(fitted_child):
    child, calls, _, _ = fitted_child
    assert mt.execute(child) == 0
    (child / "artifacts/stages/local-1s/predictions_oof.csv").write_text("corrupt")
    assert mt.execute(child) == 2
    assert calls == ["local-1s", "context-1s"]
    result = read_json(child / "result.json")
    assert result["stages"][0]["integrity_failure"]
    assert result["matching"]["status"] == "pending"


def test_browser_queue_idempotency_restart_pause_cancel_and_single_worker(parent, monkeypatch):
    from validation_studio.server import create_app
    parent_dir, _ = parent
    root = parent_dir.parent.parent
    processes = []
    class Process:
        def __init__(self, *args, **kwargs):
            self.returncode = None
            processes.append(self)
        def poll(self): return self.returncode
        def wait(self, timeout=None): self.returncode = 0; return 0
        def terminate(self): self.returncode = 0
        def kill(self): self.returncode = -9
    monkeypatch.setattr("validation_studio.server.subprocess.Popen", Process)
    url = f"/api/runs/{parent_dir.name}/multitemporal"
    with TestClient(create_app(root), base_url="http://127.0.0.1") as client:
        client.headers["X-Studio-Token"] = client.get("/api/bootstrap").json()["session_token"]
        response = client.post(url, json={})
        assert response.status_code == 200, response.text
        child = response.json()
        assert child["status"] == "waiting"
        assert client.post(url, json={}).json()["id"] == child["id"]
        assert client.post(url, json={"model": "transformer"}).status_code == 422
        client.app.state.dispatch_queue()
        assert not processes
    # The saved dependency survives shutdown without a browser or worker.
    app = create_app(root)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        client.headers["X-Studio-Token"] = client.get("/api/bootstrap").json()["session_token"]
        assert client.get(url).json()["run"]["id"] == child["id"]
        finish_parent(parent_dir, status="needs_attention")
        app.state.dispatch_queue()
        assert not processes
        finish_parent(parent_dir, unfinished=True)
        app.state.dispatch_queue()
        assert not processes
        child_url = f"/api/runs/{child['id']}"
        assert client.post(child_url + "/pause", json={}).json()["status"] == "paused"
        finish_parent(parent_dir)
        app.state.dispatch_queue()
        assert not processes
        assert client.post(child_url + "/resume", json={}).status_code == 200
        app.state.dispatch_queue()
        assert len(processes) == 1
        assert client.get(child_url).json()["status"] == "running"
        app.state.dispatch_queue()
        assert len(processes) == 1
        assert client.post(child_url + "/cancel", json={}).json()["status"] == "cancelled"
        assert read_json(parent_dir / "status.json")["status"] == "completed"


def test_inherited_worker_cancellation_holds_queue_and_download_lock(parent, monkeypatch):
    from validation_studio.server import create_app
    child = child_of(parent)
    finish_parent(parent[0])
    calls = []
    monkeypatch.setattr("validation_studio.server.subprocess.Popen", lambda *a, **k: calls.append(a))
    app = create_app(parent[0].parent.parent)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        client.headers["X-Studio-Token"] = client.get("/api/bootstrap").json()["session_token"]
        value = read_json(child / "status.json")
        value["status"] = "running"
        write_json(child / "status.json", value)
        endpoint = f"/api/runs/{child.name}"
        with mt.run_lock(child):
            stopped = client.post(endpoint + "/cancel", json={})
            assert stopped.json()["status"] == "cancelling"
            app.state.dispatch_queue()
            assert not calls
            assert client.get(endpoint + "/download").status_code == 409
            # Even a premature final status cannot bypass the live OS lock.
            value["status"] = "cancelled"
            write_json(child / "status.json", value)
            app.state.dispatch_queue()
            assert not calls
            assert client.get(endpoint + "/download").status_code == 409


def test_software_update_creates_new_idempotent_child_without_redoing_parent(parent, monkeypatch):
    from validation_studio.server import create_app
    child = child_of(parent)
    old_request = (child / "request.json").read_bytes()
    old_plan = (parent[0] / "request.json").read_bytes()
    monkeypatch.setattr(mt, "analysis_identity", lambda: {"source": "newer-child-code", "protocol": mt.PROTOCOL_VERSION})
    with TestClient(create_app(parent[0].parent.parent), base_url="http://127.0.0.1") as client:
        client.headers["X-Studio-Token"] = client.get("/api/bootstrap").json()["session_token"]
        endpoint = f"/api/runs/{parent[0].name}/multitemporal"
        prior = client.get(endpoint).json()["run"]
        assert prior["compatibility"]["can_create_new"]
        assert client.post(f"/api/runs/{child.name}/resume", json={}).status_code == 409
        fresh = client.post(endpoint, json={})
        assert fresh.status_code == 200, fresh.text
        assert fresh.json()["id"] != child.name
        assert client.post(endpoint, json={}).json()["id"] == fresh.json()["id"]
        # Updating an older waiting status must not make it the selected child.
        old_status = read_json(child / "status.json")
        old_status["status"] = "blocked"
        write_json(child / "status.json", old_status)
        assert client.get(endpoint).json()["run"]["id"] == fresh.json()["id"]
    assert (child / "request.json").read_bytes() == old_request
    assert (parent[0] / "request.json").read_bytes() == old_plan
