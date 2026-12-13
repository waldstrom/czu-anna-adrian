"""Background revised-data preparation, frozen queue and worker-lane contracts."""
from copy import deepcopy
import csv
import io
from pathlib import Path
import threading
import time

from fastapi.testclient import TestClient
from openpyxl import Workbook
import pytest

from validation_studio import revision_data, revision_lab
from validation_studio.overnight import fingerprint, run_lock
from validation_studio.runtime import digest, read_json, write_json
from validation_studio.server import create_app


def source_bytes(animal=1, replacement=None):
    data = io.StringIO(newline="")
    writer = csv.writer(data, delimiter="\t")
    writer.writerow(["Filename", *revision_data.RAW_AXES, "Date", "Time hh:mm:ss.ddd", "Marked event", ""])
    for index, code in enumerate([0, 1, 2, 3, 4, 5, 6, 7, 8]):
        writer.writerow([f"032_DT{animal}", replacement or ".1", ".2", ".3", ".4", ".5", ".6",
                         "13/08/2024", f"19:10:15.{index * 100:03d}", f"{code}.000000", ""])
    return data.getvalue().encode()


def workbook_bytes():
    book = Workbook()
    for code, behavior in enumerate(revision_data.BEHAVIORS, 1):
        book.active.append([f"{behavior},{code}.000000"])
    output = io.BytesIO()
    book.save(output)
    return output.getvalue()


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
def lab(tmp_path, monkeypatch):
    source = tmp_path / "repository"
    source.mkdir()
    paths = []
    for number in range(1, 8):
        path = source / f"032_DT{number}.txt"
        path.write_bytes(source_bytes(number))
        paths.append(path)
    workbook = source / "explanation_revision_data.xlsx"
    workbook.write_bytes(workbook_bytes())

    def inventory(*args):
        return {"available": True, "paths": [str(path) for path in paths], "workbook_path": str(workbook),
                "files": [{"name": path.name, "bytes": path.stat().st_size} for path in paths],
                "file_count": 7, "total_bytes": sum(path.stat().st_size for path in paths)}

    def build(path, dataset, parent_run_id=None):
        config = revision_lab.fixed_config(dataset["profile"])
        value = {"kind": "revision_lab", "config": config, "stages": [], "parent_run_id": parent_run_id,
                 "source": {"sha256": digest(path)}, "analysis_identity": revision_lab.analysis_identity()}
        value["plan_id"] = fingerprint(value)
        return value

    monkeypatch.setattr(revision_data, "discover_revision_inputs", inventory)
    monkeypatch.setattr(revision_lab, "analysis_identity", lambda: {"version": "fixture-stable"})
    monkeypatch.setattr(revision_lab, "build_plan", build)
    monkeypatch.setattr("validation_studio.server.subprocess.Popen", Process)
    Process.calls = []
    return tmp_path / "workspace", paths, workbook


def wait_preparation(client, *, terminal=True):
    for _ in range(500):
        overview = client.get("/api/revision-lab").json()
        state = overview.get("preparation")
        if state and (not terminal or state["status"] not in {"queued", "running"}):
            return overview
        time.sleep(.01)
    pytest.fail("Background preparation did not report its state")


def connect(root):
    return TestClient(create_app(root), base_url="http://127.0.0.1")


@pytest.mark.parametrize("finish_during_shutdown", [False, True])
def test_launcher_shutdown_preserves_a_final_worker_status(lab, monkeypatch, finish_during_shutdown):
    root, _, _ = lab
    with connect(root) as client:
        client.headers["X-Studio-Token"] = client.get("/api/bootstrap").json()["session_token"]
        assert client.post("/api/revision-lab/start", json={}).status_code == 200
        run = wait_preparation(client)["run"]
        directory = root / "runs" / run["id"]
        status_file = directory / "status.json"
        finished = {**read_json(status_file), "status": "paused", "error": None}
        worker = Process.calls[0]
        if finish_during_shutdown:
            def finish():
                write_json(status_file, finished)
                worker.returncode = 0
            monkeypatch.setattr(worker, "terminate", finish)
        else:
            write_json(status_file, finished)

    assert read_json(status_file) == finished
    assert not (directory / "cancel.requested").exists()


def test_one_click_prepares_real_sources_and_queues_exactly_one_run(lab):
    root, paths, _ = lab
    originals = [path.read_bytes() for path in paths]
    with connect(root) as client:
        client.headers["X-Studio-Token"] = client.get("/api/bootstrap").json()["session_token"]
        initial = client.get("/api/revision-lab").json()
        assert initial["source"]["available"] and initial["source"]["file_count"] == 7
        response = client.post("/api/revision-lab/start", json={})
        assert response.status_code == 200 and "preparation" in response.json()
        overview = wait_preparation(client)
        assert overview["preparation"]["status"] == "completed", overview
        assert overview["preparation"]["source_kind"] == "repository_revision"
        assert overview["preparation"]["auto_start"] is True
        assert overview["run"]["kind"] == "revision_lab"
        dataset_id = overview["preparation"]["dataset_id"]
        dataset = client.get(f"/api/datasets/{dataset_id}").json()
        assert dataset["inspection"]["row_count"] == 63
        assert dataset["profile"]["unlabelled_rows"] == 14
        assert dataset["profile"]["config"]["timestamp_policy"] == "exact_elapsed"
        assert dataset["profile"]["config"]["unlabelled_policy"] == "context_only"
        # The overnight page must distinguish the continuous source before it
        # chooses an ordinary overnight dataset. Its overview is intentionally
        # small, but must retain the profile discriminator used by the UI.
        listed = client.get("/api/overnight").json()["datasets"]
        revised = next(item for item in listed if item["id"] == dataset_id)
        assert revised["profile"]["profile_id"] == revision_data.PROFILE_ID
        assert not [item for item in listed if item["profile"]["profile_id"] != revision_data.PROFILE_ID]
        assert len(dataset["profile"]["audit_files"]) == 3
        for item in dataset["profile"]["audit_files"]:
            exported = client.get(item["url"])
            assert exported.status_code == 200
        first_run = overview["run"]["id"]
        assert client.post("/api/revision-lab/start", json={}).status_code == 200
        again = wait_preparation(client)
        assert again["run"]["id"] == first_run
        assert len(list((root / "datasets").glob("*/dataset.json"))) == 1
        assert len(Process.calls) == 1
        assert all(path.read_bytes() == before for path, before in zip(paths, originals))


def test_repeated_click_during_import_reuses_same_preparation(lab, monkeypatch):
    root, _, _ = lab
    started, release = threading.Event(), threading.Event()
    original = revision_data.import_revision_dataset
    def delayed(*args, **kwargs):
        started.set()
        assert release.wait(5)
        return original(*args, **kwargs)
    monkeypatch.setattr(revision_data, "import_revision_dataset", delayed)
    with connect(root) as client:
        client.headers["X-Studio-Token"] = client.get("/api/bootstrap").json()["session_token"]
        first = client.post("/api/revision-lab/start", json={}).json()["preparation"]
        assert started.wait(5)
        second = client.post("/api/revision-lab/start", json={}).json()["preparation"]
        assert first["id"] == second["id"]
        release.set()
        assert wait_preparation(client)["preparation"]["status"] == "completed"
        assert len(Process.calls) == 1


def test_preparation_waits_for_existing_model_worker_lane(lab):
    root, _, _ = lab
    directory = root / "runs" / ("a" * 32)
    directory.mkdir(parents=True)
    write_json(directory / "status.json", {"id": directory.name, "kind": "overnight", "status": "running"})
    with run_lock(directory):
        with connect(root) as client:
            client.headers["X-Studio-Token"] = client.get("/api/bootstrap").json()["session_token"]
            client.post("/api/revision-lab/start", json={})
            overview = wait_preparation(client)
            assert overview["preparation"]["status"] == "completed"
            assert overview["run"]["status"] == "queued"
            assert not Process.calls


def test_changed_raw_source_is_not_silently_reused_by_registered_dataset(lab):
    root, paths, _ = lab
    with connect(root) as client:
        client.headers["X-Studio-Token"] = client.get("/api/bootstrap").json()["session_token"]
        client.post("/api/revision-lab/start", json={})
        original = wait_preparation(client)
        dataset_id = original["preparation"]["dataset_id"]
        csv_path = root / "datasets" / dataset_id / "input.csv"
        before = csv_path.read_bytes()
        paths[0].write_bytes(source_bytes(1, replacement=".9"))
        client.post("/api/revision-lab/start", json={"dataset_id": dataset_id})
        failed = wait_preparation(client)
        assert failed["preparation"]["status"] == "failed"
        assert "changed" in failed["preparation"]["error"]
        assert csv_path.read_bytes() == before
        assert len(Process.calls) == 1


def test_restarted_workbench_reuses_registered_rows_and_reimports_changed_txt(lab, monkeypatch):
    from validation_studio import engine

    root, raw, _ = lab

    def start():
        with connect(root) as client:
            client.headers["X-Studio-Token"] = client.get("/api/bootstrap").json()["session_token"]
            response = client.post("/api/workbench/start", json={
                "experiment_ids": ["local"], "auto_cv": False, "fresh_run": True})
            assert response.status_code == 200
            result = wait_preparation(client)["preparation"]
            assert result["status"] == "completed", result
            return result

    initial = start()

    def unexpected_read(*args, **kwargs):
        raise AssertionError("Restart reparsed unchanged data")

    with monkeypatch.context() as patch:
        patch.setattr(revision_data, "import_revision_dataset", unexpected_read)
        patch.setattr(engine, "_read_csv", unexpected_read)
        restarted = start()
    assert restarted["dataset_id"] == initial["dataset_id"]
    assert restarted["run_id"] != initial["run_id"]

    raw[0].write_bytes(source_bytes(1, replacement=".9"))
    changed = start()
    assert changed["dataset_id"] != initial["dataset_id"]
    assert len(list((root / "datasets").glob("*/dataset.json"))) == 2


def test_multiple_raw_uploads_register_in_background_without_starting_models(lab):
    root, _, _ = lab
    files = [("files", (f"032_DT{number}.txt", source_bytes(number), "text/plain")) for number in range(1, 8)]
    files.append(("files", ("explanation_revision_data.xlsx", workbook_bytes(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")))
    with connect(root) as client:
        client.headers["X-Studio-Token"] = client.get("/api/bootstrap").json()["session_token"]
        uploaded = client.post("/api/revision-data/upload", files=files)
        assert uploaded.status_code == 200, uploaded.text
        overview = wait_preparation(client)
        assert overview["preparation"]["status"] == "completed"
        assert overview["preparation"]["source_kind"] == "uploaded_revision"
        assert overview["preparation"]["auto_start"] is False
        assert overview["preparation"]["run_id"] is None
        assert not Process.calls
        assert overview["source"]["source_kind"] == "uploaded_revision"
        dataset_id = overview["preparation"]["dataset_id"]
        client.post("/api/revision-lab/start", json={"dataset_id": dataset_id})
        started = wait_preparation(client)
        assert started["run"]["dataset_id"] == dataset_id
        assert len(Process.calls) == 1


def test_poll_during_run_publication_never_reports_completion_without_the_run(lab, monkeypatch):
    root, _, _ = lab
    with connect(root) as client:
        client.headers["X-Studio-Token"] = client.get("/api/bootstrap").json()["session_token"]
        assert client.post("/api/revision-lab/start", json={}).status_code == 200
        completed = wait_preparation(client)["preparation"]
        assert completed["status"] == "completed"
        state = root / "revision_preparations" / completed["id"] / "status.json"
        run = root / "runs" / completed["run_id"]
        # Replay publication between the run scan and the end of a poll.
        pending = root / "pending-publication"
        run.rename(pending)
        write_json(state, {**completed, "status": "running", "run_id": None})
        discover = revision_data.discover_revision_inputs

        def publish_during_discovery(*args, **kwargs):
            if pending.exists():
                pending.rename(run)
                write_json(state, completed)
            return discover(*args, **kwargs)

        monkeypatch.setattr(revision_data, "discover_revision_inputs", publish_during_discovery)
        during = client.get("/api/revision-lab").json()
        assert during["preparation"]["status"] == "running" or during["run"] is not None
        after = client.get("/api/revision-lab").json()
        assert after["preparation"]["status"] == "completed"
        assert after["run"]["id"] == completed["run_id"]


def test_fixed_settings_and_csrf_cannot_be_bypassed(lab):
    root, _, _ = lab
    with connect(root) as client:
        assert client.post("/api/revision-lab/start", json={}).status_code == 403
        client.headers["X-Studio-Token"] = client.get("/api/bootstrap").json()["session_token"]
        assert client.post("/api/revision-lab/start", json={"class_weight": "extreme"}).status_code == 422
        assert not list((root / "runs").glob("*/status.json"))


def test_source_change_between_verification_and_registration_discards_import(lab, monkeypatch):
    root, paths, _ = lab
    original = revision_data.import_revision_dataset
    def changing_source(*args, **kwargs):
        imported = original(*args, **kwargs)
        paths[0].write_bytes(source_bytes(1, replacement=".8"))
        return imported
    monkeypatch.setattr(revision_data, "import_revision_dataset", changing_source)
    with connect(root) as client:
        client.headers["X-Studio-Token"] = client.get("/api/bootstrap").json()["session_token"]
        client.post("/api/revision-lab/start", json={})
        overview = wait_preparation(client)
        assert overview["preparation"]["status"] == "failed"
        assert "changed during preparation" in overview["preparation"]["error"]
        assert not list((root / "datasets").glob("*/dataset.json"))
        assert not list((root / "datasets").glob("*/input.csv"))
        assert overview["run"] is None and not Process.calls


def test_service_restart_makes_stale_preparation_honest_and_can_restart(lab):
    root, _, _ = lab
    directory = root / "revision_preparations" / ("b" * 32)
    directory.mkdir(parents=True)
    write_json(directory / "status.json", {"id": directory.name, "status": "running", "created_at": "2000-01-01"})
    with connect(root) as client:
        client.headers["X-Studio-Token"] = client.get("/api/bootstrap").json()["session_token"]
        stale = client.get("/api/revision-lab").json()["preparation"]
        assert stale["status"] == "interrupted"
        client.post("/api/revision-lab/start", json={})
        assert wait_preparation(client)["preparation"]["status"] == "completed"
        assert len(Process.calls) == 1


def test_failed_preparation_is_visible_and_does_not_create_run(lab, monkeypatch):
    root, _, _ = lab
    def fail(*args, **kwargs):
        raise ValueError("Injected invalid float class code 5.25")
    monkeypatch.setattr(revision_data, "import_revision_dataset", fail)
    with connect(root) as client:
        client.headers["X-Studio-Token"] = client.get("/api/bootstrap").json()["session_token"]
        client.post("/api/revision-lab/start", json={})
        overview = wait_preparation(client)
        assert overview["preparation"]["status"] == "failed"
        assert "5.25" in overview["preparation"]["error"]
        assert overview["run"] is None and not Process.calls
        assert not list((root / "datasets").glob("*/dataset.json"))


def test_revision_lab_uses_its_own_resume_verifier(lab, monkeypatch):
    root, _, _ = lab
    with connect(root) as client:
        client.headers["X-Studio-Token"] = client.get("/api/bootstrap").json()["session_token"]
        client.post("/api/revision-lab/start", json={})
        overview = wait_preparation(client)
        run_id = overview["run"]["id"]
        client.post(f"/api/runs/{run_id}/cancel")
        called = []
        monkeypatch.setattr(revision_lab, "verify_request", lambda directory, request: called.append(directory.name))
        resumed = client.post(f"/api/runs/{run_id}/resume", json={})
        assert resumed.status_code == 200, resumed.text
        assert called == [run_id]
        assert resumed.json()["kind"] == "revision_lab"
