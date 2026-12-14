"""Exercise live inference and local holdouts through the actual desktop worker."""
import hashlib
from io import BytesIO

from fastapi import FastAPI
from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

from test_field_activity import predictions
from test_field_api import API, client, wait_for_job
from validation_studio import field_api
from validation_studio.field_activity import ActivityStore
from validation_studio.runtime import write_json

LABELS = f"{API}/labels?name=observations.csv"
HEADER = b"animal_id,start,end,label\n"


def _recording(client, animal, seconds=12):
    # Use a range assignment, as for a collar export without a biological ID.
    t = np.arange(seconds * 10)
    frame = pd.DataFrame(dict(Timestamp=pd.date_range("2026-01-01", periods=len(t), freq="100ms"),
                              Acc_x=np.sin(t / 7 + int(animal)), Acc_y=np.cos(t / 12),
                              Acc_z=1., Label="Foraging"))
    response = client.post(f"{API}/sources?name=collar.csv", content=frame.to_csv(index=False).encode())
    assert response.status_code == 200, response.text
    return dict(source=response.json()["id"], animal=animal)


def _intervals(client, rows):
    data = HEADER + "".join(f"{animal},2026-01-01T{start},2026-01-01T{end},{label}\n"
                            for animal, start, end, label in rows).encode()
    response = client.post(LABELS, content=data)
    assert response.status_code == 200, response.text
    return response.json()["id"], data


def _run(client, **options):
    response = client.post(f"{API}/jobs", json=dict(device="cpu", **options))
    assert response.status_code == 200, response.text
    url = f"{API}/jobs/" + response.json()["id"]
    job = wait_for_job(client, url)
    assert job["status"] == "completed", job.get("console")
    return url, job["result"]


def _table(response):
    assert response.status_code == 200, response.text
    return pd.read_csv(BytesIO(response.content), dtype={"animal_id": str}, keep_default_na=False)


def test_inference_intervals_preserve_predictions_and_agree_with_zoomed_exports(client):
    # Cross the first live batch boundary and leave a 1 ms gap between samples.
    ranges = [_recording(client, "007", seconds=532)]
    labels, data = _intervals(client, [
        ("007", "00:00:00", "00:00:02", "Resting"),
        ("007", "00:00:03", "00:00:05.5", "Walking"),
        ("007", "00:00:05.5", "00:00:07", "Resting"),
        ("007", "00:00:07", "00:00:08", "Unmapped"),
        ("007", "00:00:08", "00:00:09.012", "Resting"),
        ("007", "00:00:09.013", "00:00:10", "Resting"),
        ("007", "00:00:10", "00:00:12", "Walking"),
        ("007", "00:08:17", "00:08:22", "Walking"),
        ("008", "00:00:00", "00:08:52", "Sleeping"),
    ])
    url, result = _run(client, ranges=ranges, labels=labels, model="posture-no-mag-6")
    assert result["windows"] == 532 and result["batches"] >= 2
    assert {"comparison.json", "class_scores.csv", "confusion.csv", "labels.csv",
            "observed_predictions.csv"} <= set(result["files"])
    files = url + "/files/"
    assert client.get(files + "labels.csv").content == data
    provenance = client.get(files + "provenance.json").json()
    assert provenance["labels"]["sha256"] == hashlib.sha256(data).hexdigest()
    assert client.get(files + "activity.sqlite3").status_code == 404
    pairs = _table(client.get(files + "observed_predictions.csv"))
    assert pairs.observation_status.value_counts().to_dict() == dict(gap=517, matched=13, mixed=1, unknown=1)
    assert pairs.observed.iloc[497:502].tolist() == ["Walking"] * 5
    assert not set(pairs.observed) & {"Sleeping", "Foraging"}

    overview = client.get(url + "/activity").json()
    assert overview["revision"] >= 2 and overview["windows"] == 532
    session, = overview["sessions"]
    assert session["animal"] == "007"
    sid = session["id"]
    activity = f"{url}/activity/{sid}"
    bounds = dict(start=1.5, stop=10)
    detail = client.get(activity, params=dict(limit=5000, **bounds)).json()
    assert len(detail["trace"]["samples"]) == 85
    assert [row[5] for row in detail["tracks"]] == pairs.observation_status.iloc[1:10].tolist()
    assert len(detail["bouts"]) == detail["total"]
    label = detail["bouts"][0]["label"]
    page = client.get(activity, params=dict(label=label, limit=1, offset=0, **bounds)).json()
    assert page["bouts"] == detail["bouts"][:1]
    assert page["tracks"] == detail["tracks"]
    visible = _table(client.get(activity + "/visible.csv", params=bounds))
    pd.testing.assert_frame_equal(visible, pairs.iloc[1:10].reset_index(drop=True)[visible.columns])

    scores = client.get(url + "/comparison").json()
    assert scores == client.get(files + "comparison.json").json()
    assert scores["scored"] == 13 and scores["unknown_labels"] == {"Unmapped": 1}
    good = pairs[pairs.observation_status == "matched"]
    assert scores["accuracy"] == (good.prediction == good.observed).mean()
    scope = dict(session=sid, threshold=.8, **bounds)
    zoom = client.get(url + "/comparison", params=scope).json()
    assert zoom["windows"] == len(visible)
    assert zoom["scored"] == ((visible.observation_status == "matched") & (visible.confidence >= .8)).sum()
    assert zoom["scored"] + zoom["abstained"] == zoom["matched"] == 5

    embedded, _ = _run(client, ranges=ranges, model="posture-no-mag-6")
    assert client.get(embedded + "/comparison").json()["matched"] == 532
    assert client.get(embedded + "/files/predictions.csv").content == client.get(files + "predictions.csv").content
    for path in ("/comparison?threshold=-1", "/comparison?animal=008", "/comparison?stop=1",
                 f"/activity/{sid}?start=6&stop=3", f"/activity/{sid}?limit=5001", f"/activity/{sid}?offset=-1",
                 f"/activity/{sid}/visible.csv?start=1000", "/activity/99999"):
        assert client.get(url + path).status_code in (404, 422), path


def test_training_uses_external_labels_and_exposes_only_held_out_seconds(client):
    animals = ["001", "002"]
    ranges = [_recording(client, animal) for animal in animals]
    labels, _ = _intervals(client, [(animal, *period) for animal in animals for period in [
        ("00:00:01", "00:00:04", "Resting"),
        ("00:00:05", "00:00:09.012", "Walking"),
        ("00:00:09.013", "00:00:10", "Walking"),
        ("00:00:10", "00:00:11", "Resting"),
    ]])
    url, result = _run(client, mode="training", ranges=ranges, labels=labels, rounds=2, loao=True)
    assert result["classes"] == ["Resting", "Walking"]
    scores = client.get(url + "/comparison").json()
    assert scores["scored"] == result["windows"] == 16
    assert scores["complete_seconds"] == 24 and scores["without_prediction"] == 8
    assert scores["time_coverage"] == pytest.approx(2/3)
    assert scores["accuracy"] == result["metrics"]["accuracy"]
    assert scores["macro_f1"] == pytest.approx(result["metrics"]["macro_f1"])
    assert scores["confusion"] == result["metrics"]["confusion_matrix"]["matrix"]
    for fold in result["metrics"]["folds"]:
        selected = client.get(url + "/comparison", params={"animal": fold["animal_id"]}).json()
        assert selected["windows"] == 8
        assert selected["accuracy"] == fold["oa"]
        assert selected["macro_f1"] == pytest.approx(fold["macro_f1"])
    sessions = client.get(url + "/activity").json()["sessions"]
    assert {s["animal"] for s in sessions} == set(animals)
    for session in sessions:
        assert session["seconds"] == 12
        sid = session["id"]
        shown = client.get(f"{url}/activity/{sid}").json()
        assert [row[0] for row in shown["tracks"]] == [1, 2, 3, 5, 6, 7, 8, 10]
        gap = client.get(url + "/comparison", params=dict(session=sid, start=9, stop=10)).json()
        assert gap["windows"] == 0 and gap["accuracy"] is None
        assert gap["time_coverage"] == 0 and gap["without_prediction"] == 1

    # The deployment fit also predicts the gaps. Changing a display cutoff
    # must never overwrite the independent scores of the held-out animals.
    key = url.rsplit("/", 1)[1]
    fitted, _ = _run(client, ranges=ranges, labels=labels, model=key, threshold=1.)
    assert client.get(fitted).json()["result"]["training_overlap"] == {"shared_sources": 2, "shared_ids": animals}
    full = client.get(fitted + "/comparison?threshold=0").json()
    assert full["windows"] == 24 and full["scored"] == 16 and full["gap"] == 8
    filtered = client.get(fitted + "/comparison?threshold=1").json()
    assert filtered == client.get(fitted + "/files/comparison.json").json()
    assert filtered["abstained"] == 16 and filtered["accuracy"] is None
    assert client.get(url + "/comparison").json() == scores


def test_malformed_and_overlapping_interval_files_never_start_jobs(client):
    row = b"007,2026-01-01T00:00:01,2026-01-01T00:00:02,Resting\n"
    assert client.post(LABELS, content=HEADER + row, headers={"X-Studio-Token": ""}).status_code == 403
    for data in (b"", HEADER, row, HEADER + row + row, HEADER + row.replace(b"02,", b"00,"),
                 HEADER + row.replace(b"Resting", b"\xff"), HEADER + row.replace(b"T00:", b"Invalid")):
        response = client.post(LABELS, content=data)
        assert response.status_code == 422 and response.json()["detail"]
    spec = dict(model="posture-no-mag-6", ranges=[_recording(client, "007")])
    for labels in ("missing", "0" * 32):
        assert client.post(f"{API}/jobs", json=dict(labels=labels, **spec)).status_code in (404, 422)
    assert client.get(f"{API}/history").json()["jobs"] == []


def test_interval_upload_limits_and_tsv_metadata(client, monkeypatch):
    from validation_studio import field_labels

    data = (HEADER + b"007,2026-01-01T00:00:01,2026-01-01T00:00:02,Resting\n").replace(b",", b"\t")
    assert client.post(f"{API}/labels?name=test.exe", content=data).status_code == 422
    url = f"{API}/labels?name=test.tsv"
    monkeypatch.setattr(field_labels, "MAX_BYTES", len(data))
    assert client.post(url, content=iter([data, b"x"])).status_code == 413
    uploaded = client.post(url, content=data).json()
    assert uploaded["animals"] == uploaded["intervals"] == 1
    assert uploaded["sha256"] == hashlib.sha256(data).hexdigest()


def test_live_snapshots_page_past_300_and_defer_downloads(tmp_path):
    # Pause between two commits in-process so no assertion races a subprocess.
    desktop = field_api.Desktop(tmp_path)
    job = desktop.current = desktop.jobs / ("a" * 32)
    status = dict(id=job.name, mode="inference", status="running")
    write_json(job / "status.json", status)
    app = FastAPI()
    app.include_router(field_api.router(desktop))
    url = f"{API}/jobs/{job.name}"
    data = predictions(675)
    with TestClient(app) as live, ActivityStore(job) as store:
        assert live.get(url + "/activity").status_code == 404
        for revision, left, right in [(1, 0, 325), (2, 325, 675)]:
            store.append(data.iloc[left:right])
            info = dict(revision=revision, windows=right, threshold=0, classes=["Rest", "Walk"])
            write_json(job / "activity.json", info)
            assert live.get(url).json()["activity"] == info
            assert live.get(url + "/activity").json()["bout_count"] == right
            view = live.get(url + "/activity/0?limit=5000&offset=300").json()
            assert len(view["bouts"]) == right - 300
            assert len(view["tracks"]) == right
            assert live.get(url + "/comparison").json()["scored"] == right
            assert live.get(url + "/activity/0/visible.csv").status_code == 409
        write_json(job / "status.json", dict(status, status="stopped"))
        assert live.get(url + "/activity").status_code == 409
        assert live.get(url + "/comparison").status_code == 409
