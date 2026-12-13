"""Report-only retirement uses the normal worker lane and preserves frozen input."""
from copy import deepcopy
from contextlib import ExitStack
import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from validation_studio import overnight, worker
from validation_studio.runtime import digest, read_json, write_json
from validation_studio.server import create_app


@pytest.fixture
def legacy_workspace(tmp_path, monkeypatch):
    source = tmp_path / "study.csv"
    source.write_text("animal,value\nDT1,1\n")
    config = overnight.fixed_config(threads=1)
    stages = overnight.fixed_stages(config)
    last = deepcopy(stages[-1])
    last.update(id="window-0p1s", label="0.1-second output intervals", priority=9,
                artifacts_path="stages/window-0p1s", required=False)
    last["config"] = deepcopy(config)
    last["config"]["models"] = ["xgboost"]
    last["config"]["importance"]["enabled"] = False
    last["config"]["features"].update(window_seconds=.1, stride_seconds=.1)
    stages.append(last)
    plan = {"ok": True, "plan_id": "legacy-frozen-plan", "config": config,
            "stages": stages, "source": {"sha256": digest(source), "filename": source.name},
            "analysis_identity": {"source": "older-numerical-code"}, "assumptions": []}
    folder = tmp_path / "runs" / ("a" * 32)
    overnight.initialize_run(folder, source, {"demo": True}, plan)
    state = read_json(folder / "status.json")
    state.update(status="failed", error="PermissionError: [WinError 5]")
    write_json(folder / "status.json", state)
    for stage in stages[:-1]:
        stage["status"] = "completed"
        output = folder / "artifacts" / stage["artifacts_path"]
        output.mkdir(parents=True)
        # UI eligibility uses presence only. The actual finalizer's strict
        # checksum/fold verification is exercised in test_overnight.py.
        write_json(output / "analysis_result.json", {})
        write_json(output / "completion.json", {})
    stages[-1]["status"] = "failed"
    write_json(folder / "result.json", {"kind": "overnight", "plan_id": plan["plan_id"],
               "status": "needs_attention", "stages": stages})
    started = []

    class Process:
        def __init__(self, *args, **kwargs):
            self.returncode = None
            started.append(self)
        def poll(self):
            return self.returncode
        def wait(self, timeout=None):
            self.returncode = 0
            return 0
        def terminate(self):
            self.returncode = 0
        def kill(self):
            self.returncode = 0

    monkeypatch.setattr("validation_studio.server.subprocess.Popen", Process)
    with TestClient(create_app(tmp_path), base_url="http://127.0.0.1") as client:
        client.headers["X-Studio-Token"] = client.get("/api/bootstrap").json()["session_token"]
        yield client, folder, started


def test_retirement_api_reuses_worker_lane_and_never_rewrites_request(legacy_workspace):
    client, folder, started = legacy_workspace
    original = (folder / "request.json").read_bytes()
    frozen = (folder / "artifacts/overnight_plan.json").read_bytes()
    endpoint = f"/api/runs/{folder.name}"
    visible = client.get(endpoint).json()["ten_hz_retirement"]
    assert visible["available"] and visible["eligible"]
    assert visible["verification"] == "required_on_finalize"
    assert client.post(endpoint + "/finish-without-10hz", headers={"X-Studio-Token": "wrong"}).status_code == 403
    response = client.post(endpoint + "/finish-without-10hz")
    assert response.status_code == 200, response.text
    assert response.json()["operation"] == "finish_without_10hz"
    assert response.json()["status"] == "running"
    assert len(started) == 1
    assert client.post(endpoint + "/finish-without-10hz").status_code == 200
    assert len(started) == 1
    assert (folder / "request.json").read_bytes() == original
    assert (folder / "artifacts/overnight_plan.json").read_bytes() == frozen


def test_retirement_refuses_missing_retained_analysis(legacy_workspace):
    client, folder, started = legacy_workspace
    (folder / "artifacts/stages/axes-only/completion.json").unlink()
    response = client.post(f"/api/runs/{folder.name}/finish-without-10hz")
    assert response.status_code == 409
    assert "axes-only" in response.json()["detail"]
    assert not started


def test_retirement_refuses_an_external_live_writer(legacy_workspace):
    client, folder, started = legacy_workspace
    with overnight.run_lock(folder):
        response = client.post(f"/api/runs/{folder.name}/finish-without-10hz")
        assert response.status_code == 409
    assert not started


def test_report_only_retry_via_resume_preserves_old_numerical_identity(legacy_workspace):
    client, folder, started = legacy_workspace
    state = read_json(folder / "status.json")
    state.update(status="needs_attention", operation="finish_without_10hz")
    write_json(folder / "status.json", state)
    original = (folder / "request.json").read_bytes()
    response = client.post(f"/api/runs/{folder.name}/resume", json={"hours": 1})
    assert response.status_code == 200, response.text
    assert response.json()["operation"] == "finish_without_10hz"
    assert len(started) == 1
    assert (folder / "request.json").read_bytes() == original


def test_report_only_pause_names_the_report_step(legacy_workspace):
    client, folder, _ = legacy_workspace
    endpoint = f"/api/runs/{folder.name}"
    assert client.post(endpoint + "/finish-without-10hz").status_code == 200
    response = client.post(endpoint + "/pause")
    assert response.json()["status"] == "pausing"
    assert "current report step" in response.json()["progress"]["message"]
    assert "outer fold" not in response.json()["progress"]["message"]


@pytest.mark.parametrize("status", ["running", "pausing"])
@pytest.mark.parametrize("inspect_via", ["poll", "queue"])
def test_inherited_worker_death_after_service_start_is_recoverable(tmp_path, status, inspect_via):
    folder = tmp_path / "runs" / ("c" * 32)
    folder.mkdir(parents=True)
    write_json(folder / "request.json", {"kind": "overnight"})
    write_json(folder / "status.json", {"id": folder.name, "kind": "overnight", "status": status,
               "operation": "finish_without_10hz"})
    with ExitStack() as worker_lock:
        worker_lock.enter_context(overnight.run_lock(folder))
        with TestClient(create_app(tmp_path), base_url="http://127.0.0.1") as client:
            assert client.get(f"/api/runs/{folder.name}").json()["status"] == status
            worker_lock.close()
            if inspect_via == "queue":
                client.app.state.dispatch_queue()
            response = client.get(f"/api/runs/{folder.name}").json()
            assert response["status"] == "failed"
            assert response["operation"] == "finish_without_10hz"
            assert "inherited worker stopped" in response["error"]
            assert response["finished_at"]


@pytest.mark.parametrize("status", ["completed", "paused", "cancelled"])
def test_inherited_worker_terminal_status_survives_lock_release(tmp_path, status):
    folder = tmp_path / "runs" / ("c" * 32)
    folder.mkdir(parents=True)
    write_json(folder / "request.json", {"kind": "overnight"})
    state = {"id": folder.name, "kind": "overnight", "status": "running", "operation": "finish_without_10hz"}
    write_json(folder / "status.json", state)
    with ExitStack() as worker_lock:
        worker_lock.enter_context(overnight.run_lock(folder))
        with TestClient(create_app(tmp_path), base_url="http://127.0.0.1") as client:
            state["status"] = status
            write_json(folder / "status.json", state)
            worker_lock.close()
            response = client.get(f"/api/runs/{folder.name}").json()
            assert response["status"] == status
            assert "error" not in response


@pytest.mark.parametrize("status", ["running", "pausing", "queued", "waiting"])
def test_unobserved_launch_and_pending_markers_are_not_failed(tmp_path, status):
    # Keep the worker lane busy so the background dispatcher cannot start the
    # queued example while this test inspects its untouched saved marker.
    blocker = tmp_path / "runs" / ("e" * 32)
    blocker.mkdir(parents=True)
    write_json(blocker / "status.json", {"id": blocker.name, "kind": "overnight", "status": "completed"})
    with overnight.run_lock(blocker):
        with TestClient(create_app(tmp_path), base_url="http://127.0.0.1") as client:
            folder = tmp_path / "runs" / ("d" * 32)
            folder.mkdir(parents=True)
            write_json(folder / "request.json", {"kind": "overnight"})
            write_json(folder / "status.json", {"id": folder.name, "kind": "overnight", "status": status,
                       "operation": "finish_without_10hz"})
            assert client.get(f"/api/runs/{folder.name}").json()["status"] == status


def test_worker_dispatches_retirement_without_numerical_execution(tmp_path, monkeypatch):
    write_json(tmp_path / "request.json", {"kind": "overnight"})
    write_json(tmp_path / "status.json", {"operation": "finish_without_10hz"})
    called = []
    monkeypatch.setattr(overnight, "finalize_without_10hz", lambda folder: called.append(folder) or 0)
    def forbidden(*args, **kwargs):
        raise AssertionError("Numerical queue must not run for report-only retirement")
    monkeypatch.setattr(overnight, "execute", forbidden)
    assert worker.execute(tmp_path) == 0
    assert called == [tmp_path]


def test_automatic_presets_remove_point_one_outputs_but_keep_native_input_rate():
    from validation_studio.experiments import default_plan
    root = Path(__file__).resolve().parents[1]
    template = json.loads((root / "templates/reviewer_campaign.json").read_text())
    for plan in (default_plan(), template):
        assert plan["temporal_windows"] == [1, 2, 3]
        assert 10 in plan["acquisition_hz"]
        assert plan["sensor_ablations"] == ["without_magnetometer"]
    assert overnight.fixed_config()["features"]["target_hz"] == 10
    current = overnight.current_stages(overnight.fixed_config())
    assert len(current) == 6
    assert all(s["config"]["features"]["include_vedba"] for s in current)
    legacy = overnight.fixed_stages(overnight.fixed_config())
    assert [s["id"] for s in legacy] == list(overnight.RETAINED_STAGE_IDS)
    assert [s["id"] for s in legacy if not s["config"]["features"]["include_vedba"]] == ["no-vedba", "axes-only"]
