"""Exercise the browser workflow against the real local server and worker."""
import hashlib
from io import BytesIO
import time
from types import SimpleNamespace

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

from validation_studio import field_api, field_jobs
from validation_studio.runtime import write_json
from validation_studio.server import create_app
from validation_studio.study_models import ROOT

API = "/api/field"


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path), base_url="http://127.0.0.1") as session:
        session.headers["X-Studio-Token"] = session.get("/api/bootstrap").json()["session_token"]
        yield session


def recording():
    # Exactly 20 Hz to make original row offsets distinguishable from grid offsets.
    t = np.arange(240)
    return pd.DataFrame({
        "Timestamp": pd.date_range("2026-01-01", periods=len(t), freq="50ms"),
        "Acc_x": np.sin(t / 8), "Acc_y": np.cos(t / 10), "Acc_z": 1.0,
    }).to_csv(index=False).encode()


def upload(client, **params):
    response = client.post(f"{API}/sources", content=recording(), params={"name": "test.csv", **params})
    assert response.status_code == 200, response.text
    return response.json()


def wait_for_job(client, url):
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        response = client.get(url)
        assert response.status_code == 200, response.text
        job = response.json()
        if job["status"] not in ("queued", "running"):
            return job
        time.sleep(.1)
    pytest.fail(f"Job did not finish. Last status was {job}")


def test_cpu_job_preserves_source_offsets_and_exports(client):
    first = upload(client, start=10, stop=130)
    second = upload(client, name="renamed.csv", start=90, stop=230)
    assert first["sha256"] == second["sha256"] == hashlib.sha256(recording()).hexdigest()
    assert (first["source_rows"], first["rows"], first["sampling"]) == (120, 60, "resampled")
    source = f"{API}/sources/{first['id']}"
    prepared = client.get(source + "/samples.csv.gz")
    table = pd.read_csv(BytesIO(prepared.content), compression="gzip")
    assert len(table) == 60 and np.isfinite(table.vedba).all()
    assert client.get(source + "/source.json").json() == first
    assert client.get(source + "/trace.json").json()["seconds"] == pytest.approx(6)
    for private in ("samples.parquet", "upload.csv"):
        assert client.get(source + "/" + private).status_code == 404

    # Both imports contain original row 91. Overlap by one row must be refused
    # even under another file name, another offset and another animal ID.
    ranges = [{"source": first["id"], "first": 1, "last": 81, "animal": "007"},
              {"source": second["id"], "first": 1, "last": 80, "animal": "010"}]
    spec = {"ranges": ranges, "model": "posture-no-mag-6", "device": "cpu"}
    overlap = client.post(f"{API}/jobs", json=spec)
    assert overlap.status_code == 422 and "overlap" in overlap.text
    assert not client.get(f"{API}/history").json()["jobs"]

    ranges[0]["last"] = 80
    # Distinct segments of one animal must never merge across boundaries.
    ranges.append({"source": second["id"], "first": 81, "last": 140, "animal": "010"})
    launch = client.post(f"{API}/jobs", json=spec)
    assert launch.status_code == 200, launch.text
    key = launch.json()["id"]
    url = f"{API}/jobs/{key}"
    job = wait_for_job(client, url)
    assert job["status"] == "completed", job
    result = job["result"]
    assert len(result["sessions"]) == 3
    assert client.get(url + "/sessions/1").json()["trace"]["id"] == "010"
    assert client.get(url + "/sessions/3").status_code == 404
    assert client.get(url + "/sessions/-1").status_code == 404
    budget = pd.read_csv(BytesIO(client.get(url + "/files/time_budgets.csv").content))
    assert budget.seconds.sum() == 11 and budget.fraction.sum() == pytest.approx(2.)
    assert result["device"] == "cpu" and result["windows"] == 11
    assert "Completed" in job["console"]
    assert client.get(f"{API}/history").json()["jobs"][0]["id"] == key
    assert {"trace.json", "provenance.json", "analysis.json", "features.csv.gz", "feature_definitions.csv",
            "predictions.csv", "bouts.csv"} <= set(result["files"])
    files = url + "/files/"
    for filename in result["files"] + ["console.log", "request.json", "result.json"]:
        response = client.get(files + filename)
        assert response.status_code == 200 and response.content, filename
    assert client.get(files + "status.json").status_code == 404
    assert client.get(files + "model.ubj").status_code == 404
    predictions = pd.read_csv(BytesIO(client.get(files + "predictions.csv").content), dtype={"animal_id": str})
    assert predictions.groupby("animal_id").size().to_dict() == {"007": 4, "010": 7}
    assert predictions.session.nunique() == 3
    assert pd.to_datetime(predictions.start).min() == pd.Timestamp("2026-01-01 00:00:00.5")
    assert pd.to_datetime(predictions.end).max() == pd.Timestamp("2026-01-01 00:00:11.5")
    np.testing.assert_allclose(predictions.filter(regex="^probability_").sum(axis=1), 1, atol=1e-6)
    assert pd.read_csv(BytesIO(client.get(files + "bouts.csv").content)).seconds.sum() == 11
    provenance = client.get(files + "provenance.json").json()
    assert provenance["model_sha256"] == hashlib.sha256((ROOT / spec["model"] / "model.ubj").read_bytes()).hexdigest()
    metadata = ROOT / spec["model"] / "model.json"
    assert provenance["model_metadata_sha256"] == hashlib.sha256(metadata.read_bytes()).hexdigest()
    assert provenance["training_input_sha256"] == client.get(f"{API}/study/evaluation.json").json()["input_sha256"]
    assert [r["applied"]["source_rows"] for r in provenance["ranges"]] == [80, 80, 60]
    assert [r["applied"]["rows"] for r in provenance["ranges"]] == [40, 40, 30]
    assert [r["applied"]["animals"] for r in provenance["ranges"]] == [["007"], ["010"], ["010"]]
    assert [r["applied"]["session_prefix"] for r in provenance["ranges"]] == ["1/", "2/", "3/"]
    assert not any("applied" in r for r in client.get(files + "request.json").json()["ranges"])


def test_worker_failure_reports_missing_axes_and_preserves_input(client):
    src = upload(client)
    launch = client.post(f"{API}/jobs", json={"model": "motion-6", "device": "cpu",
                                              "ranges": [{"source": src["id"]}]})
    assert launch.status_code == 200, launch.text
    url = f"{API}/jobs/{launch.json()['id']}"
    job = wait_for_job(client, url)
    assert job["status"] == "failed" and "magnet" in job["error"].lower(), job
    assert "magnet" in client.get(url + "/files/console.log").text.lower()
    assert client.get(url + "/files/predictions.csv").status_code == 404
    assert client.get(f"{API}/sources/{src['id']}/source.json").json() == src


def test_bad_ranges_unknown_ids_and_invalid_model_requests(client, monkeypatch):
    src = upload(client)
    key = src["id"]
    assert src["needs_id"]
    base = {"ranges": [{"source": key}], "model": "motion-6", "device": "cpu"}
    for invalid in ([], [{"source": "bad"}], [{"source": "0" * 32}],
                    [{"source": key, "first": 0}], [{"source": key, "last": 241}],
                    [{"source": key, "first": 33, "last": 32}]):
        assert client.post(f"{API}/jobs", json={**base, "ranges": invalid}).status_code == 422
    assert client.post(f"{API}/jobs", json={**base, "model": "foreign.ubj"}).status_code == 404
    assert client.post(f"{API}/jobs", json={**base, "model": None}).status_code == 422
    assert client.get(f"{API}/jobs/bad").status_code == 404
    assert client.delete(f"{API}/sources/bad").status_code == 404
    for mode in ("training", "finetune"):
        assert client.post(f"{API}/jobs", json={**base, "mode": mode, "loao": True}).status_code == 422
    monkeypatch.setattr(field_jobs, "MAX_ROWS", 100)
    limited = client.post(f"{API}/jobs", json={**base, "mode": "training", "model": None, "loao": False})
    assert limited.status_code == 422 and "prepared samples" in limited.text
    assert client.delete(f"{API}/sources/{key}").status_code == 200
    assert client.get(f"{API}/history").json() == {"jobs": [], "sources": []}


def test_rejected_upload_is_not_saved(client, tmp_path, monkeypatch):
    url = f"{API}/sources?name=test.csv"
    assert client.post(url, content=recording(), headers={"X-Studio-Token": ""}).status_code == 403
    assert client.post(f"{API}/sources?name=weights.joblib", content=b"data").status_code == 422
    for invalid in (b"", b"x,y\n1,2\n"):
        assert client.post(url, content=invalid).status_code == 422
    monkeypatch.setattr(field_api, "LIMIT", 64)
    assert client.post(url, content=recording()).status_code == 413
    assert client.post(url, content=iter([b"0" * 40, b"1" * 40])).status_code == 413
    assert not list((tmp_path / "field/sources").iterdir())


def test_large_upload_admission_checks_storage_and_completeness(client, tmp_path, monkeypatch):
    url = f"{API}/sources?name=recording.csv"
    size = 2 * 1024**3 + 1
    remaining = field_api.DISK_RESERVE + 2 * size
    monkeypatch.setattr(field_api.shutil, "disk_usage", lambda _: SimpleNamespace(free=remaining))
    # The size alone is acceptable. Truncation must still be detected.
    headers = {"Content-Length": str(size)}
    failed = client.post(url, content=recording(), headers=headers)
    assert failed.status_code == 422 and "incomplete" in failed.text
    remaining -= 1
    assert client.post(url, content=recording(), headers=headers).status_code == 507
    remaining = field_api.DISK_RESERVE + len(recording())
    assert client.post(url, content=iter([recording()])).status_code == 507
    assert client.get(f"{API}/import-status").json() == {}
    assert not list((tmp_path / "field/sources").iterdir())
    assert not list((tmp_path / "field").glob("incoming-*"))


def test_insufficient_space_mid_preparation_rolls_back(client, tmp_path, monkeypatch):
    from validation_studio import recordings
    data = recording()
    monkeypatch.setattr(recordings, "MAX_ROWS", 120)

    def disk_usage(directory):
        # Simulate the disk filling up after the first part was prepared.
        staged = list(directory.glob("*/samples.parquet")) if directory.name.startswith(".preparing-") else []
        return SimpleNamespace(free=0 if staged else 4 * 1024**3)

    monkeypatch.setattr(field_api.shutil, "disk_usage", disk_usage)
    response = client.post(f"{API}/sources?name=test.csv", content=data)
    assert response.status_code == 507 and "disk space" in response.text
    assert not list((tmp_path / "field/sources").iterdir())
    assert not list((tmp_path / "field").glob(".preparing-*"))
    assert client.get(f"{API}/import-status").json() == {}


def test_paper_assets_and_sample_import(client):
    study = f"{API}/study/"
    assert client.get(study + "model.ubj").status_code == 404
    assert client.get(study + "evaluation.json").json()["folds"] == 140
    assert client.get(study + "paper_example.png").headers["content-type"] == "image/png"
    data = client.get(study + field_api.SAMPLE.name).content
    preview = client.get(study + "preview.json").json()
    assert hashlib.sha256(data).hexdigest() == preview["audit"]["sha256"]
    response = client.post(f"{API}/sources?sample=true&start=0&stop=100")
    assert response.status_code == 200, response.text
    sample = response.json()
    assert sample["study_codes"] and sample["animals"] == ["DT1"]
    assert sample["rows"] == sample["source_rows"] == 100
    assert sample["sampling"] == "native"


def test_real_animal_id_equal_to_temporary_filename_survives(client):
    body = pd.read_csv(BytesIO(recording())).assign(Animal_ID="upload").to_csv(index=False).encode()
    response = client.post(f"{API}/sources?name=another-name.csv", content=body)
    assert response.status_code == 200, response.text
    assert not response.json()["needs_id"]
    assert response.json()["animals"] == ["upload"]


def test_previous_worker_is_interrupted_in_both_status_views(client, tmp_path):
    key = "a" * 32
    folder = tmp_path / "field/jobs" / key
    folder.mkdir()
    write_json(folder / "status.json", {"id": key, "status": "running", "created": "2026-01-01"})
    assert client.get(f"{API}/history").json()["jobs"][0]["status"] == "interrupted"
    assert client.get(f"{API}/jobs/{key}").json()["status"] == "interrupted"
    assert client.post(f"{API}/jobs/{key}/stop").status_code == 409


@pytest.mark.parametrize("member,first", [("samples.parquet", 1), ("upload.csv", 3)])
def test_changed_inputs_are_rejected_before_fitting(client, tmp_path, member, first):
    info = upload(client)
    ranges = field_jobs.selections(tmp_path / "field/sources", [{"source": info["id"], "animal": "", "first": first}])
    path = tmp_path / "field/sources" / info["id"] / member
    path.write_bytes(b"modified")
    with pytest.raises(ValueError, match="changed"):
        list(field_jobs.frames(tmp_path / "field/sources", ranges, lambda line: None))


def test_directory_upload_has_ordered_reusable_parts(client, tmp_path, monkeypatch):
    from validation_studio import recordings
    monkeypatch.setattr(recordings, "MAX_ROWS", 125)
    data = recording()
    collection = "9" * 32
    response = client.post(f"{API}/sources", content=data, params={
        "name": "field/007/collar.csv", "collection": collection, "folder_ids": True})
    assert response.status_code == 200, response.text
    parts = response.json()["parts"]
    assert len(parts) == 2
    assert sum(p["source_rows"] for p in parts) == 240
    assert parts[0]["source_stop"] == parts[1]["source_start"]
    assert [p["part_index"] for p in parts] == [1, 2]
    assert {p["sha256"] for p in parts} == {hashlib.sha256(data).hexdigest()}
    for p in parts:
        assert p["suggested_animal"] == "007" and p["collection"] == collection
        assert p["name"] == "field/007/collar.csv"
    assert client.get(f"{API}/history").json()["sources"][::-1] == parts
    assert client.get(f"{API}/import-status").json() == {}
    # Each prepared part fits under this simulated training limit, but the
    # combined recording is longer. Check both validation and worker reads.
    monkeypatch.setattr(field_jobs, "MAX_ROWS", 100)
    ranges = [{"source": p["id"], "animal": "007", "first": 1} for p in parts]
    folder = tmp_path / "field/sources"
    selected = field_jobs.selections(folder, ranges, inference=True)
    with pytest.raises(ValueError, match="prepared samples"):
        list(field_jobs.frames(folder, selected, print))
    stream = field_jobs.frames(folder, selected, print, inference=True)
    assert sum(len(frame) for frame in stream) == sum(p["rows"] for p in parts) > 100
    job = client.post(f"{API}/jobs", json={"ranges": ranges, "model": "posture-no-mag-6", "device": "cpu"})
    assert job.status_code == 200, job.text
    result = wait_for_job(client, f"{API}/jobs/" + job.json()["id"])
    assert result["status"] == "completed", result
    assert result["result"]["windows"] == 12
    assert not result["result"].get("sessions")
    page = client.get(f"{API}/jobs/{job.json()['id']}/activity/0?offset=50000001")
    assert page.status_code == 200 and page.json()["bouts"] == []


def test_folder_paths_and_hardware_profile(client, monkeypatch):
    for name in ("../a.csv", "/ddmt/b.csv", "C:/records/c.csv", "a/../b.csv", "d\\test.csv"):
        assert client.post(f"{API}/sources", params={"name": name}, content=recording()).status_code == 422
    assert client.post(f"{API}/sources?name=x.csv&collection=invalid", content=recording()).status_code == 422
    monkeypatch.setenv("DEER_STUDIO_SETUP_DETAIL", "Verified on startup")
    for profile in ("cpu", "cuda"):
        monkeypatch.setenv("DEER_STUDIO_PROFILE", profile)
        report = client.get(f"{API}/hardware").json()
        assert report["profile"] == profile and report["setup"] == "Verified on startup"
        assert report["cuda_ready"] == (profile == "cuda")


def test_paper_api_includes_all_recordings_and_models(client):
    root = f"{API}/study/"
    series = client.get(root + "paper_series.json").json()
    assert len(series["sessions"]) == 15 and len(series["classes"]) == 20
    assert len(pd.read_csv(BytesIO(client.get(root + "paper_series.csv").content))) == 300


def test_study_settings_are_read_only_and_match_the_paper(client):
    study = client.get(f"{API}/study/evaluation.json").json()
    src = upload(client)
    for model in (m for m in study["models"] if m["packaged"]):
        key = model["id"]
        before = (ROOT / key / "model.json").read_bytes()
        url = f"{API}/models/{key}"
        response = client.get(url)
        assert response.content == before
        metadata = response.json()
        assert metadata["training_windows"] == study["windows"]
        assert metadata["input_sha256"] == study["input_sha256"]
        assert metadata["config"]["features"]["include_magnetometer"] == model["mag"]
        assert metadata["classes"] == [c["label"] for c in model["classes"]]
        assert client.post(url, json={}).status_code == 405
        job = client.post(f"{API}/jobs", json={"ranges": [{"source": src["id"]}],
                          "mode": "finetune", "model": key, "loao": False})
        assert job.status_code == 422 and "read only" in job.text
    assert client.get(f"{API}/models/unknown").status_code == 404
    assert not client.get(f"{API}/history").json()["jobs"]


def test_synthetic_demo_runs_local_animal_holdouts(client):
    response = client.post(f"{API}/synthetic")
    assert response.status_code == 200, response.text
    src = response.json()
    assert src["synthetic"] and not src["example"] and not src["study_codes"]
    assert len(src["animals"]) == 7 and src["sessions"] == 14
    assert client.get(f"{API}/sources/{src['id']}/source.json").json() == src
    job = client.post(f"{API}/jobs", json={"mode": "training", "ranges": [{"source": src["id"]}],
                      "device": "cpu", "rounds": 2, "loao": True, "use_mag": True})
    assert job.status_code == 200 and job.json()["model"] is None
    url = f"{API}/jobs/{job.json()['id']}"
    done = wait_for_job(client, url)
    assert done["status"] == "completed", done
    assert done["synthetic"] is True
    assert len(done["result"]["metrics"]["folds"]) == 7
    assert client.get(url + "/files/provenance.json").json()["ranges"][0]["input"]["synthetic"]
