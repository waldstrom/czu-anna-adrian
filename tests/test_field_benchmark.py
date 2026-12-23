"""Setup benchmarks should measure field workloads without creating research runs."""
import shutil
import threading
import time
from types import SimpleNamespace

import pytest

from test_field_api import API, client, recording, upload
from deer_studio import field_api, field_benchmark as benchmark, field_engine
from deer_studio.runtime import digest, read_json

URL = f"{API}/benchmark"


def _ok(response):
    assert response.status_code == 200, response.text
    return response.json()


def _wait(client, timeout=320):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        report = _ok(client.get(URL))
        if report["status"] != "running":
            return report
        time.sleep(.1)
    pytest.fail(f"Benchmark still running after {timeout}s. Last stage: {report['stage']}")


@pytest.fixture
def active_benchmark(tmp_path):
    desktop = SimpleNamespace(lock=threading.RLock(), importing=threading.Lock())
    desktop.importing.acquire()
    job = benchmark.Benchmark(desktop)
    job.path = tmp_path
    job.started = time.perf_counter()
    job.cancelled = False
    job.process = SimpleNamespace(wait=lambda timeout: None, returncode=0)
    job.result = benchmark.new_report()
    return job


def test_poll_keeps_last_progress_during_windows_replacement(active_benchmark, monkeypatch):
    job = active_benchmark
    path = job.path / "progress.json"
    benchmark.write_json(path, {**job.result, "stage": "CPU · Feature extraction"})
    previous = job.get()
    assert previous["stage"] == "CPU · Feature extraction"
    with monkeypatch.context() as patch:
        def locked(file, *args, **kwargs):
            assert file == path
            raise PermissionError(13, "Permission denied", str(file))

        patch.setattr(type(path), "read_text", locked)
        report = job.get()
        assert report["status"] == "running" and report["stage"] == previous["stage"]
        assert report["elapsed_s"] >= previous["elapsed_s"]
    benchmark.write_json(path, {**job.result, "stage": "CPU · Model training"})
    assert job.get()["stage"] == "CPU · Model training"


@pytest.mark.parametrize("persistent", [False, True])
def test_final_progress_lock_is_retried_and_releases_worker(active_benchmark, monkeypatch, persistent):
    job = active_benchmark
    attempts = []

    def read_progress(path):
        attempts.append(path)
        if persistent or len(attempts) == 1:
            raise PermissionError(13, "Permission denied", str(path))
        return {**job.result, "status": "completed", "stage": "Completed"}

    monkeypatch.setattr(benchmark, "read_json", read_progress)
    job._watch()
    assert not job.running and not job.desktop.importing.locked()
    if persistent:
        assert len(attempts) == 4
        assert job.get()["status"] == "failed"
        assert "Permission denied" in job.get()["error"]
    else:
        assert len(attempts) == 2
        assert job.get()["status"] == "completed"


def test_real_cpu_benchmark_reports_workloads_without_altering_history(client, monkeypatch):
    monkeypatch.setenv("DEER_STUDIO_PROFILE", "cpu")
    # Keep the full study-sized workload but share CPU fairly with other tests.
    monkeypatch.setenv("LOKY_MAX_CPU_COUNT", "2")
    assert _ok(client.get(URL))["status"] == "idle"
    assert client.post(URL, headers={"X-Studio-Token": ""}).status_code == 403
    source = upload(client)
    history = _ok(client.get(f"{API}/history"))
    assert _ok(client.post(URL))["status"] == "running"
    report = _wait(client)
    assert report["status"] == "completed", report
    assert report["elapsed_s"] > 0
    assert report["hardware"]["cuda_ready"] is False
    rows = {t["id"]: t for t in report["tests"] if t["device"] == "cpu"}
    assert {"prepare", "features", "fit", "inference", "pipeline"} <= rows.keys()
    for row in rows.values():
        assert row["status"] == "completed", row
        assert row["ms"] > 0 and row["count"] > 0
        assert row["per_second"] == pytest.approx(1000 * row["count"] / row["ms"], rel=.01)
    assert rows["prepare"]["count"] == 46_748 and rows["prepare"]["unit"] == "samples"
    assert rows["features"]["count"] == rows["pipeline"]["count"] == 4_749
    assert rows["fit"]["count"] == benchmark.FIT_ROWS >= 80_000
    workload = report["workload"]
    assert workload["model"] == "motion-6"
    assert workload["features"] == 140 and workload["classes"] == 6
    assert workload["rounds"] == benchmark.ROUNDS >= 200
    assert rows["inference"]["count"] == benchmark.FIT_ROWS
    trials = rows["inference"]["trials_ms"]
    assert len(trials) == 3 and min(trials) > 0
    assert rows["inference"]["ms"] == sorted(trials)[1]
    for key in ("features", "inference", "pipeline"):
        assert rows[key]["realtime"] > 0
    assert report["hardware"]["benchmark_ms"]["cpu"] == rows["fit"]["ms"]
    assert report["hardware"]["benchmark_ms"]["cuda"] is None
    gpu = [t for t in report["tests"] if t["device"] == "cuda"]
    assert {t["id"] for t in gpu} == {"inference", "fit"}
    assert all(t["status"] == "skipped" and t["ms"] is None for t in gpu)
    assert _ok(client.get(f"{API}/history")) == history
    assert _ok(client.get(f"{API}/sources/{source['id']}/source.json")) == source


def test_cancel_releases_the_single_worker_slot(client, monkeypatch):
    monkeypatch.setenv("DEER_STUDIO_PROFILE", "cpu")
    source = upload(client)
    spec = {"model": "posture-no-mag-6", "device": "cpu", "ranges": [{"source": source["id"]}]}
    assert _ok(client.post(URL))["status"] == "running"
    assert client.post(URL).status_code == 409
    assert client.post(f"{API}/jobs", json=spec).status_code == 409
    assert client.post(f"{API}/batches", json=spec).status_code == 409
    assert client.post(f"{API}/sources?name=busy.csv", content=recording()).status_code == 409
    assert client.post(URL + "/stop", headers={"X-Studio-Token": ""}).status_code == 403
    _ok(client.post(URL + "/stop"))
    assert _wait(client)["status"] == "cancelled"
    assert not _ok(client.get(f"{API}/history"))["jobs"]
    # The scheduler must regain the same slot immediately after cancellation.
    batch = _ok(client.post(f"{API}/batches", json=spec))
    assert client.post(URL).status_code == 409
    _ok(client.post(f"{API}/batches/{batch['id']}/cancel"))


def test_timeout_terminates_the_worker_and_releases_imports(client, tmp_path, monkeypatch):
    monkeypatch.setattr(benchmark, "TIMEOUT", 0)
    _ok(client.post(URL))
    report = _wait(client, timeout=10)
    assert report["status"] == "failed" and "exceeded" in report["error"]
    assert not list((tmp_path / "field").glob("benchmark-*"))
    assert not _ok(client.get(f"{API}/history"))["jobs"]
    upload(client)
    # A fresh attempt must not inherit any error from the previous worker.
    monkeypatch.setattr(benchmark, "TIMEOUT", 300)
    retry = _ok(client.post(URL))
    assert retry["status"] == "running" and retry["error"] is None
    assert _ok(client.post(URL + "/stop"))["status"] == "cancelled"


@pytest.fixture
def windows_sample(tmp_path, monkeypatch):
    folder = tmp_path / "example_data"
    path = folder / "revision-dataset" / benchmark.SOURCE
    path.parent.mkdir(parents=True)
    shutil.copyfile(field_api.EXAMPLES / "archive.json", folder / "archive.json")
    original = field_api.SAMPLE.read_bytes().replace(b"\r\n", b"\n")
    path.write_bytes(original.replace(b"\n", b"\r\n"))
    monkeypatch.setattr(field_api, "EXAMPLES", folder)
    return path


def test_windows_benchmark_uses_exact_study_bytes_without_modifying_checkout(tmp_path, monkeypatch, windows_sample):
    monkeypatch.setenv("DEER_STUDIO_PROFILE", "cpu")
    monkeypatch.setattr(benchmark, "FIT_ROWS", 1024)
    monkeypatch.setattr(benchmark, "ROUNDS", 2)
    before = digest(windows_sample)
    expected = read_json(field_api.EXAMPLES / "archive.json")[f"revision-dataset/{benchmark.SOURCE}"]
    assert before != expected
    report = benchmark.run_suite(benchmark.new_report(), lambda state: None, tmp_path)
    assert report["status"] == "completed", report
    workload = report["workload"]
    assert workload["source_normalized"] is True
    assert workload["source_sha256"] == digest(tmp_path / benchmark.SOURCE) == expected
    assert (workload["samples"], workload["windows"]) == (46_748, 4_749)
    assert digest(windows_sample) == before


def test_benchmark_rejects_changed_sensor_values_even_with_crlf(tmp_path, monkeypatch, windows_sample):
    monkeypatch.setenv("DEER_STUDIO_PROFILE", "cuda")
    changed = windows_sample.read_bytes().replace(b"0.356201", b"0.356202", 1)
    windows_sample.write_bytes(changed)
    monkeypatch.setattr(field_api, "prepare", lambda *args: pytest.fail("Read an unverified recording"))
    report = benchmark.run_suite(benchmark.new_report(), lambda state: None, tmp_path)
    assert report["status"] == "failed" and "Checksum mismatch" in report["error"]
    assert report["hardware"]["cuda_ready"] is None
    assert all(t["status"] == "skipped" for t in report["tests"] if t["device"] == "cuda")
    assert windows_sample.read_bytes() == changed
    assert not (tmp_path / benchmark.SOURCE).exists()


def test_bom_recovery_is_limited_to_benchmark_scratch(tmp_path, windows_sample, client):
    windows_sample.write_bytes(b"\xef\xbb\xbf" + windows_sample.read_bytes())
    response = client.get(f"{API}/study/{windows_sample.name}")
    assert response.status_code == 409 and "Checksum mismatch" in response.text
    assert client.post(f"{API}/sources?sample=true").status_code == 409
    source, expected = field_api._study_recording(windows_sample.stem, scratch=tmp_path)
    assert source != windows_sample and digest(source) == expected


def test_benchmark_rechecks_the_source_after_preparation(tmp_path, monkeypatch):
    monkeypatch.setattr(field_api, "prepare", lambda *args: {"sha256": "changed", "source_rows": 1})
    report = benchmark.run_suite(benchmark.new_report(), lambda state: None, tmp_path)
    assert report["status"] == "failed" and "changed during preparation" in report["error"]
    assert report["workload"]["samples"] is None


def test_failed_preparation_reports_the_stage_without_fabricating_timings(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("insufficient space for prepared recording")

    monkeypatch.setattr(field_api, "prepare", fail)
    report = benchmark.run_suite(benchmark.new_report(), lambda state: None, tmp_path)
    assert report["status"] == "failed" and "insufficient space" in report["error"]
    assert [t["id"] for t in report["tests"] if t["status"] == "failed"] == ["prepare"]
    for row in report["tests"]:
        assert row["status"] in {"skipped", "failed"}
        assert row["ms"] is None and row["per_second"] is None


def test_cuda_failure_keeps_cpu_results_and_records_the_failed_stage(tmp_path, monkeypatch):
    # Simulate a driver failure with a visible GPU and a smaller second fit.
    monkeypatch.setattr(benchmark, "FIT_ROWS", 1024)
    monkeypatch.setattr(benchmark, "ROUNDS", 2)
    monkeypatch.setenv("LOKY_MAX_CPU_COUNT", "2")
    monkeypatch.setenv("DEER_STUDIO_PROFILE", "cuda")
    inventory = field_engine.hardware()
    inventory["gpus"] = ["Test GPU"]
    monkeypatch.setattr(field_engine, "hardware", lambda probe=False: inventory)
    predict, fit = field_engine._predict, field_engine._fit

    def predict_device(model, matrix, classes, params):
        if params["device"] == "cuda":
            raise RuntimeError("CUDA driver unavailable")
        return predict(model, matrix, classes, params)

    def fit_device(matrix, labels, params, base=None):
        if params["device"] == "cuda":
            raise RuntimeError("CUDA driver unavailable")
        assert matrix.shape == (benchmark.FIT_ROWS, 140)
        assert len(set(labels)) == 6
        return fit(matrix, labels, params, base)

    monkeypatch.setattr(field_engine, "_predict", predict_device)
    monkeypatch.setattr(field_engine, "_fit", fit_device)
    stages = set()
    report = benchmark.new_report()
    benchmark.run_suite(report, lambda state: stages.add(state["stage"]), tmp_path)
    assert report["status"] == "completed", report
    assert len(stages) >= 5
    assert report["hardware"]["cuda_ready"] is False
    assert report["hardware"]["benchmark_ms"]["cuda"] is None
    assert report["hardware"]["benchmark_ms"]["cpu"] > 0
    cpu = [row for row in report["tests"] if row["device"] == "cpu"]
    cuda = [row for row in report["tests"] if row["device"] == "cuda"]
    assert cpu and all(row["status"] == "completed" and row["ms"] > 0 for row in cpu)
    assert any(row["status"] == "failed" and "CUDA driver unavailable" in row["detail"] for row in cuda)
    assert all(row["ms"] is None for row in cuda)
