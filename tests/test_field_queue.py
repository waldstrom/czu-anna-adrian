"""Desktop inference queues survive individual worker failures and application restarts."""
from contextlib import contextmanager
from io import BytesIO
import json
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace
from zipfile import ZipFile

from fastapi.testclient import TestClient

from test_field_api import API, client
from validation_studio import field_api, field_jobs, field_queue, recordings
from validation_studio.runtime import read_json, write_json
from validation_studio.server import create_app

BATCHES = f"{API}/batches"
OPTIONS = {"model": "posture-no-mag-6", "device": "cpu", "threshold": .41, "vedba_source": "ddmt"}


def _ok(response):
    assert response.status_code == 200, response.text
    return response.json()


def _record(client, index, rows=60, *, stream=False):
    data = "Acc_x,Acc_y,Acc_z,VeDBA\n" + "".join(f"{index},{r % 5},1,0.2\n" for r in range(rows))
    params = {"name": f"collar-{index}.csv", "rate": 10, "stream": stream}
    source = _ok(client.post(f"{API}/sources", params=params, content=data.encode()))
    return [{"source": part["id"], "animal": f"D{index}"} for part in source.get("parts", [source])]


def _start(client, ranges, **options):
    batch = _ok(client.post(BATCHES, json={**OPTIONS, "ranges": ranges, **options}))
    return f"{BATCHES}/{batch['id']}"


def _wait(client, url, status, running=None):
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        batch = _ok(client.get(url))
        run = batch["items"][running]["run"] if running is not None else None
        if batch["status"] == status and (running is None or run and run["status"] == "running"):
            return batch
        if batch["status"] in {"completed", "failed", "cancelled"}:
            break
        time.sleep(.05)
    raise AssertionError(f"Expected {status} for {url}, got {batch}")


def test_queue_continues_after_failed_inference_and_retries_only_that_file(client, tmp_path, monkeypatch):
    # Run real CPU inference. A damaged table fails in the first subprocess.
    first = _record(client, 1)
    table = tmp_path / "field/sources" / first[0]["source"] / "samples.parquet"
    original = table.read_bytes()
    table.write_bytes(b"damaged")
    monkeypatch.setattr(recordings, "MAX_ROWS", 120)
    parts = _record(client, 2, rows=240)
    assert len(parts) == 2
    interval = {"start": 1000, "stop": 15000}
    # Even when selected in reverse, parts must run together in logger order.
    url = _start(client, first + parts[::-1], interval=interval)
    batch = _wait(client, url, "failed")
    broken, success = batch["items"]
    assert broken["status"] == "failed" and "changed" in broken["error"]
    assert success["status"] == "completed"
    job_url = f"{API}/jobs/{success['job']}"
    job = _ok(client.get(job_url))
    assert job["batch_id"] == batch["id"] and job["result"]["windows"] == 14
    request = _ok(client.get(job_url + "/files/request.json"))
    assert [item["source"] for item in request["ranges"]] == [part["source"] for part in parts]
    assert all(item["animal"] == "D2" for item in request["ranges"])
    for key in ("device", "threshold", "vedba_source"):
        assert request["options"][key] == OPTIONS[key]
    assert request["options"]["interval"] == interval
    ddmt = client.get(job_url + "/ethogram")
    assert ddmt.status_code == 200
    with ZipFile(BytesIO(client.get(url + "/export/ddmt").content)) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["items"][0]["error"] == broken["error"]
        assert "folder" not in manifest["items"][0]
        names = [n for n in archive.namelist() if n.endswith(".csv")]
        assert len(names) == 1 and names[0].startswith(manifest["items"][1]["folder"])
        assert archive.read(names[0]) == ddmt.content

    table.write_bytes(original)
    _ok(client.post(url + "/retry"))
    retried, kept = _wait(client, url, "completed")["items"]
    assert retried["attempts"] == 2 and retried["job"] != broken["job"]
    assert kept["attempts"] == 1 and kept["job"] == success["job"]
    with ZipFile(BytesIO(client.get(url + "/export/csv").content)) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert len(archive.namelist()) == 7
        for item in manifest["items"]:
            assert item["status"] == "completed"
            for name in ["predictions.csv", "bouts.csv", "time_budgets.csv"]:
                original = client.get(f"{API}/jobs/{item['job']}/files/{name}")
                assert original.status_code == 200
                assert archive.read(item["folder"] + name) == original.content
    assert client.get(url + "/export/other").status_code == 422
    history = _ok(client.get(f"{API}/history"))
    assert [b["id"] for b in history["batches"]] == [batch["id"]]
    assert {j["id"] for j in history["jobs"]} == {item["job"] for item in (broken, retried, kept)}
    assert client.post(url + "/retry").status_code == 409


class _Worker:
    """Control only the subprocess boundary, leaving dispatch and persistence live."""
    def __init__(self, directory):
        self.path = directory / "status.json"
        self.code = None
        write_json(self.path, {**read_json(self.path), "status": "running"})

    def finish(self):
        write_json(self.path.parent / "result.json", {"files": [], "windows": 6})
        write_json(self.path, {**read_json(self.path), "status": "completed", "windows": 6})
        self.code = 0

    def terminate(self):
        self.code = -15

    kill = terminate

    def poll(self):
        return self.code

    def wait(self, timeout=None):
        if self.code is None:
            raise subprocess.TimeoutExpired("field_jobs", timeout)
        return self.code


def _workers(monkeypatch, *, automatic=False):
    started = []
    monkeypatch.setattr(field_queue, "POLL_SECONDS", .01)

    def launch(command, **kwargs):
        assert not started or started[-1].poll() is not None
        worker = _Worker(Path(command[-1]))
        started.append(worker)
        if automatic:
            worker.finish()
        return worker

    monkeypatch.setattr(field_api, "subprocess", SimpleNamespace(
        Popen=launch, STDOUT=subprocess.STDOUT, TimeoutExpired=subprocess.TimeoutExpired))
    return started


def test_queue_runs_dozens_without_browser_and_rejects_duplicate_ranges(client, monkeypatch):
    workers = _workers(monkeypatch, automatic=True)
    ranges = [_record(client, i)[0] for i in range(32)]
    # Duplicate one source in the middle. It must never get two predictions.
    url = _start(client, ranges[:9] + [ranges[8]] + ranges[9:])
    deadline = time.monotonic() + 30
    while len(workers) < 31 and time.monotonic() < deadline:
        time.sleep(.05)
    assert len(workers) == 31
    items = _wait(client, url, "failed")["items"]
    assert [item["name"] for item in items] == [f"collar-{i}.csv" for i in range(32)]
    assert items[8]["status"] == "failed" and "overlap" in items[8]["error"]
    assert [item["job"] for item in items if item["status"] == "completed"] == [
        worker.path.parent.name for worker in workers]


def test_calendar_and_batch_accept_more_ranges_than_a_single_worker(client, monkeypatch):
    # Model 95 selections per file without writing millions of sensor rows.
    # Each indexed range has its own 1 s interval on the same logger clock.
    ranges = []
    for index in range(32):
        source, = _record(client, index, rows=950, stream=True)
        ranges.extend(dict(source, first=r + 1, last=r + 10) for r in range(0, 950, 10))
    assert field_jobs.MAX_RANGES == 2048 < len(ranges) <= field_jobs.MAX_BATCH_RANGES
    day, = _ok(client.post(f"{API}/calendar", json=ranges))["days"]
    assert day["samples"] == 32 * 950 and len(day["files"]) == 32
    bounds = _ok(client.post(f"{API}/timeline/bounds", json=ranges))
    assert bounds == {"start": 0, "stop": 95_000}
    query = dict(ranges=ranges, step=1000, **bounds)
    profile = _ok(client.post(f"{API}/timeline", json=query))
    assert [row[1] for row in profile["bins"]] == [320] * 95
    for options in ({"mode": "training"}, {"mode": "inference"}, {"interval": bounds}):
        response = client.post(f"{API}/jobs", json={**OPTIONS, "vedba_source": "calculated",
                                                   "ranges": ranges, **options})
        assert response.status_code == 422 and "2,048" in response.text
    workers = _workers(monkeypatch)
    url = _start(client, ranges, interval=bounds)
    items = _wait(client, url, "running", running=0)["items"]
    assert len(items) == 32 and len(workers) == 1
    assert len(read_json(workers[0].path.parent / "request.json")["ranges"]) == 95
    _ok(client.post(url + "/cancel"))
    workers[0].finish()
    _wait(client, url, "cancelled")


def test_excessive_ranges_fail_only_the_affected_file(client, monkeypatch):
    workers = _workers(monkeypatch, automatic=True)
    too_many = _record(client, 1) * (field_jobs.MAX_RANGES + 1)
    url = _start(client, too_many + _record(client, 2))
    failed, success = _wait(client, url, "failed")["items"]
    assert failed["status"] == "failed" and failed["job"] is None
    assert "2,048 ranges per file" in failed["error"] and "collar-1.csv" in failed["error"]
    assert success["status"] == "completed" and len(workers) == 1


def test_single_retry_preserves_other_failures_and_successes(client, monkeypatch):
    workers = _workers(monkeypatch)
    url = _start(client, [_record(client, i)[0] for i in range(3)])
    for index in (0, 1):
        _wait(client, url, "running", running=index)
        workers[index].code = 1  # abrupt exit, with no terminal status document
    _wait(client, url, "running", running=2)
    workers[2].finish()
    before = _wait(client, url, "failed")["items"]
    assert all("exited" in it["error"] for it in before[:2])
    assert client.post(url + "/retry?item=2").status_code == 409
    assert client.post(url + "/retry?item=3").status_code == 422
    assert client.post(url + "/resume?item=1").status_code == 422
    _ok(client.post(url + "/retry?item=1"))
    _wait(client, url, "running", running=1)
    workers[3].finish()
    after = _wait(client, url, "failed")["items"]
    assert after[0] == before[0] and after[2] == before[2]
    assert after[1]["status"] == "completed" and after[1]["attempts"] == 2
    assert after[1]["job"] != before[1]["job"]


@contextmanager
def _desktop(directory):
    with TestClient(create_app(directory), base_url="http://127.0.0.1") as session:
        session.headers["X-Studio-Token"] = session.get("/api/bootstrap").json()["session_token"]
        yield session


def test_pause_restart_resume_and_cancel_preserve_finished_files(tmp_path, monkeypatch):
    workers = _workers(monkeypatch)
    with _desktop(tmp_path) as session:
        ranges = [_record(session, i)[0] for i in range(3)]
        spec = {**OPTIONS, "ranges": ranges}
        url = _start(session, ranges)
        _wait(session, url, "running", running=0)
        assert session.post(BATCHES, json=spec).status_code == 409
        with _desktop(tmp_path) as reader:
            assert _ok(reader.get(url))["items"][0]["status"] == "running"
            assert reader.post(BATCHES, json=spec).status_code == 409
            assert reader.post(url + "/cancel").status_code == 409
        assert _ok(session.post(url + "/pause"))["status"] == "pausing"
        workers[0].finish()
        paused = _wait(session, url, "paused")
        assert [it["status"] for it in paused["items"]] == ["completed", "queued", "queued"]
        assert session.post(f"{API}/jobs", json=spec).status_code == 409
        assert session.delete(f"{API}/sources/{ranges[2]['source']}").status_code == 409
        _ok(session.post(url + "/resume"))
        _wait(session, url, "running", running=1)
        assert len(workers) == 2
    # A fresh app and session see the saved backlog, including the interrupted file.
    with _desktop(tmp_path) as session:
        saved = _ok(session.get(url))
        assert saved["status"] == "paused"
        assert [it["status"] for it in saved["items"]] == ["completed", "queued", "queued"]
        assert saved["items"][0]["job"] == workers[0].path.parent.name
        assert session.post(BATCHES, json=spec).status_code == 409
        _ok(session.post(url + "/resume"))
        _wait(session, url, "running", running=1)
        assert len(workers) == 3
        assert _ok(session.post(url + "/cancel"))["status"] == "cancelling"
        workers[-1].finish()
        done = _wait(session, url, "cancelled")
        assert [it["status"] for it in done["items"]] == ["completed", "completed", "cancelled"]
        assert done["items"][1]["job"] == workers[-1].path.parent.name
        assert done["items"][2]["job"] is None
        assert len(workers) == 3


def test_restart_reconciles_worker_completion_before_queue_checkpoint(tmp_path, monkeypatch):
    workers = _workers(monkeypatch)
    with _desktop(tmp_path) as session:
        url = _start(session, [_record(session, i)[0] for i in range(2)])
        active = _wait(session, url, "running", running=0)
        checkpoint = tmp_path / "field/batches" / f"{active['id']}.json"
        last_saved = read_json(checkpoint)
    # Reproduce a crash after a worker committed, before the queue recorded it.
    write_json(checkpoint, last_saved)
    workers[0].finish()
    with _desktop(tmp_path) as session:
        saved = _ok(session.get(url))
        assert saved["status"] == "paused"
        assert [it["status"] for it in saved["items"]] == ["completed", "queued"]
        _ok(session.post(url + "/resume"))
        _wait(session, url, "running", running=1)
        workers[1].finish()
        assert [it["attempts"] for it in _wait(session, url, "completed")["items"]] == [1, 1]


def test_invalid_queue_requests_create_no_batches_or_jobs(client, monkeypatch):
    ranges = _record(client, 1)
    monkeypatch.setattr(field_queue, "MAX_BATCH_RANGES", 1)
    for invalid in ({"ranges": []}, {"ranges": ranges * 2}, {"ranges": [{"source": "unknown"}]},
                    {"model": None}, {"mode": "training"}):
        response = client.post(BATCHES, json={**OPTIONS, "ranges": ranges, **invalid})
        assert response.status_code == 422, response.text
    history = _ok(client.get(f"{API}/history"))
    assert history.get("batches", []) == history["jobs"] == []
