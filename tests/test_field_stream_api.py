"""Compare deferred DDMT inference with a prepared recording through the desktop API."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
import subprocess
from threading import Event
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from test_field_api import API, client, wait_for_job
from test_field_queue import BATCHES, _wait as wait_for_batch
from validation_studio import field_api, field_jobs, recordings

ORIGIN = pd.Timestamp("2026-01-31 23:55:00.300")
PART = 3000


def _ddmt():
    # Four parts, crossing midnight after the first. Distinct movement near
    # each seam helps detect missing samples or accidental context resets.
    t = np.arange(4 * PART)
    clock = pd.date_range(ORIGIN, periods=len(t), freq="100ms")
    rng = np.random.default_rng(42)
    data = pd.DataFrame({
        "Animal_ID": "DT8", "Session": "collar", "Date": clock.strftime("%d/%m/%Y"),
        "Time hh:mm:ss.ddd": clock.strftime("%H:%M:%S.%f").str[:-3],
        "Acc_x": np.sin(t / 5) + rng.normal(0, .1, len(t)),
        "Acc_y": np.cos(t / 11), "Acc_z": 1 + .2 * np.sin(t / 27),
        "VeDBA": .01 + .2 * np.abs(np.sin(t / 17)), "Marked event": np.where(t % 75 < 40, 1, 2),
    })
    return data.to_csv(index=False).encode()


def _ok(response):
    assert response.status_code == 200, response.text
    return response.json()


def _stream(client, monkeypatch, raw):
    # Exercise the live part target while still below the ordinary import limit.
    monkeypatch.setattr(field_api, "STREAM_ROWS", PART)
    parts = _ok(client.post(f"{API}/sources?name=collar.csv&stream=true&paper=true", content=raw))["parts"]
    assert len(parts) == 4 and all(p["deferred"] for p in parts)
    return parts


def _spec(parts, **options):
    return {"model": "posture-no-mag-6", "device": "cpu",
            "ranges": [{"source": part["id"]} for part in parts], **options}


def _start(client, spec):
    key = _ok(client.post(f"{API}/jobs", json=spec))["id"]
    return f"{API}/jobs/{key}"


def _predictions(client, url):
    job = wait_for_job(client, url)
    assert job["status"] == "completed", job
    response = client.get(url + "/files/predictions.csv")
    assert response.status_code == 200, response.text
    return pd.read_csv(BytesIO(response.content))


def test_live_predictions_precede_final_part_and_match_prepared_recording(client, monkeypatch):
    raw = _ddmt()
    prepared = _ok(client.post(f"{API}/sources?name=collar.csv&paper=true", content=raw))
    reference = _predictions(client, _start(client, _spec([prepared])))
    parts = _stream(client, monkeypatch, raw)
    assert len(reference) == 1200
    last, resume = Event(), Event()
    read = recordings.load_recording

    def hold_last(path, *args, **kwargs):
        if Path(path).parent.name == parts[-1]["id"]:
            last.set()
            if not resume.wait(timeout=30):
                raise RuntimeError("Test did not release the last recording part.")
        return read(path, *args, **kwargs)

    # Substitute only process dispatch so the test can stop sensor decoding
    # before the final part. All features, predictions and exports are real.
    with ThreadPoolExecutor(max_workers=1) as pool:
        def dispatch(command, **kwargs):
            future = pool.submit(field_jobs.execute, Path(command[-1]))
            return SimpleNamespace(poll=lambda: 0 if future.done() else None,
                                   wait=future.result, terminate=resume.set)

        monkeypatch.setattr(recordings, "load_recording", hold_last)
        monkeypatch.setattr(field_api, "subprocess", SimpleNamespace(
            Popen=dispatch, STDOUT=subprocess.STDOUT, TimeoutExpired=subprocess.TimeoutExpired))
        url = _start(client, _spec(parts))
        try:
            assert last.wait(timeout=30), _ok(client.get(url))
            job = _ok(client.get(url))
            assert job["status"] == "running" and job.get("activity"), job
            assert job["block"] == job["ranges"] == 4
            assert job["recording"] == "collar.csv"
            n = job["activity"]["windows"]
            assert 0 < n < len(reference)
            assert _ok(client.get(url + "/activity"))["windows"] == n
            visible = _ok(client.get(url + "/activity/0", params={"start": 0, "stop": 5}))
            assert [row[6] for row in visible["tracks"]] == reference.prediction.head(5).tolist()
            np.testing.assert_allclose([row[3] for row in visible["tracks"]], reference.confidence.head(5))
        finally:
            resume.set()
        streamed = _predictions(client, url)

    pd.testing.assert_frame_equal(streamed, reference, atol=1e-6, rtol=1e-6)
    overview = _ok(client.get(url + "/activity"))
    assert len(overview["sessions"]) == 1 and overview["windows"] == 1200
    assert client.get(url + "/ethogram").status_code == 200


def test_batch_decodes_only_selected_parts_and_enforces_raw_integrity(client, tmp_path, monkeypatch):
    raw = _ddmt()
    prepared = _ok(client.post(f"{API}/sources?name=reference.csv&paper=true", content=raw))
    parts = _stream(client, monkeypatch, raw)
    files = [tmp_path / "field" / "sources" / p["id"] / "upload.csv" for p in parts]
    assert all(path.is_file() and not (path.parent / "samples.parquet").exists() for path in files)
    assert client.post(f"{API}/jobs", json=_spec(parts, mode="training", model=None, loao=False)).status_code == 422

    # Missing parts outside the selected dates must not be read. The interval
    # begins off the integer-second boundary and spans one internal seam.
    files[0].unlink()
    files[-1].unlink()
    begin = ORIGIN.value // 1_000_000 + 450_200
    selection = {"interval": {"start": begin, "stop": begin + 193_080}, "vedba_source": "ddmt"}
    # Queue the split file and the prepared import side by side. Each
    # original recording must result in one run, even across an internal seam.
    batch = _ok(client.post(BATCHES, json=_spec(parts + [prepared], **selection)))
    streamed, regular = wait_for_batch(client, f"{BATCHES}/{batch['id']}", "completed")["items"]
    url = f"{API}/jobs/{streamed['job']}"
    predictions = _predictions(client, url)
    reference = _predictions(client, f"{API}/jobs/{regular['job']}")
    pd.testing.assert_frame_equal(predictions, reference, atol=1e-6, rtol=1e-6)
    assert len(predictions) == 193
    assert pd.Timestamp(predictions.start.iat[0]) == pd.Timestamp(begin, unit="ms")
    assert pd.Timestamp(predictions.end.iat[-1]) == pd.Timestamp(begin + 193_000, unit="ms")
    provenance = _ok(client.get(url + "/files/provenance.json"))
    assert [(v["first"], v["last"]) for v in provenance["ranges"]] == [(1503, 3000), (1, 433)]
    assert provenance["options"]["vedba_source"] == "ddmt"

    files[2].write_bytes(b"changed")
    damaged = _start(client, _spec(parts, **selection))
    job = wait_for_job(client, damaged)
    assert job["status"] == "failed" and "changed" in job["error"]
    assert client.get(damaged + "/files/predictions.csv").status_code == 404


def test_stream_preflight_accounts_for_only_selected_raw_and_resampled_rows(client, tmp_path, monkeypatch):
    # One part with two sessions, 20 Hz and 1 Hz. The same number of input
    # rows becomes either 50 or 991 prepared samples depending on the choice.
    clock = pd.date_range(ORIGIN, periods=100, freq="50ms").append(
        pd.date_range(ORIGIN + pd.Timedelta("1h"), periods=100, freq="1s"))
    data = pd.DataFrame(dict(Timestamp=clock, Session=["fast"] * 100 + ["slow"] * 100,
                             Acc_x=.1, Acc_y=.2, Acc_z=1.))
    source = _ok(client.post(f"{API}/sources?stream=true&name=mixed.csv", content=data.to_csv(index=False)))
    assert source["rows"] == 1041 and source["deferred"]
    folder = tmp_path / "field" / "sources"
    disk = SimpleNamespace(free=256 * 1024**2 + 50 * 300)
    memory = SimpleNamespace(available=250_000)
    monkeypatch.setattr(field_jobs, "shutil", SimpleNamespace(disk_usage=lambda _: disk))
    monkeypatch.setattr(field_jobs, "psutil", SimpleNamespace(virtual_memory=lambda: memory))

    def select(first):
        ranges = [dict(source=source["id"], first=first, last=first + 99)]
        return field_jobs.selections(folder, ranges, inference=True)

    assert len(select(1)) == 1
    with pytest.raises(ValueError, match="disk"):
        select(101)
    disk.free = 1024**3
    with pytest.raises(ValueError, match="RAM"):
        select(101)
    memory.available = 100_000
    with pytest.raises(ValueError, match="RAM"):
        select(1)
