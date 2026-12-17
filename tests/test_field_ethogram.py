"""Check DDMT's fixed row positions and the saved-run export boundary."""
import csv
from io import BytesIO, StringIO
from zipfile import ZipFile

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from test_field_api import API, client, upload, wait_for_job
from validation_studio.field_ethogram import codebook
from validation_studio.runtime import write_json
from validation_studio.server import create_app


def parse(data):
    assert data.startswith(b"type,code,Red (0-255),Green (0-255),Blue (0-255),\r\n")
    rows = list(csv.reader(StringIO(data.decode("utf-8"))))
    assert all(len(row) == 6 for row in rows)
    assert [int(row[1]) for row in rows[1:15]] == list(range(1, 15))
    assert all(0 <= int(c) <= 255 for row in rows[1:15] for c in row[2:5])
    assert rows[15][0].startswith("DO NOT MOVE THIS LINE OR DELETE ANY OF THE LINES ABOVE IT.")
    assert rows[16] == ["date", "start", "duration", "behavior", "decimal", "events width"]
    assert all(row[-1] == "0" for row in rows[17:])
    return {row[1]: row[0] for row in rows[1:15]}, rows[17:]


def test_ddmt_uses_full_saved_run_after_restart_and_source_removal(tmp_path):
    with TestClient(create_app(tmp_path), base_url="http://127.0.0.1") as client:
        client.headers["X-Studio-Token"] = client.get("/api/bootstrap").json()["session_token"]
        src = upload(client)
        spec = {"model": "posture-no-mag-6", "device": "cpu", "threshold": 1,
                "ranges": [{"source": src["id"], "animal": "005", "first": 11, "last": 210}]}
        key = client.post(f"{API}/jobs", json=spec).json()["id"]
        url = f"{API}/jobs/{key}"
        done = wait_for_job(client, url)
        assert done["status"] == "completed", done
        assert done["ddmt_codes"]["Fast locomotion"] == 9
        assert done["ddmt_codes"]["Uncertain"] == 10
    with TestClient(create_app(tmp_path), base_url="http://127.0.0.1") as restarted:
        restarted.headers["X-Studio-Token"] = restarted.get("/api/bootstrap").json()["session_token"]
        assert restarted.delete(f"{API}/sources/{src['id']}").status_code == 200
        saved, = restarted.get(f"{API}/history").json()["jobs"]
        assert saved["id"] == key and saved["threshold"] == 1 and saved["windows"] == 10
        download = restarted.get(url + "/ethogram")
        assert download.status_code == 200 and download.headers["content-type"].startswith("text/csv")
        assert f'ddmt-{key[:8]}.csv' in download.headers["content-disposition"]
        names, rows = parse(download.content)
        assert names["10"] == "Uncertain"
        assert rows == [["01/01/2026", "00:00:00", "10", "10", "0.5", "0"]]
        assert restarted.get(url + "/ethogram?session=0").content == download.content
        table = pd.read_csv(BytesIO(restarted.get(url + "/files/predictions.csv").content))
        assert table.label.eq("Uncertain").all() and not table.prediction.eq("Uncertain").any()


def test_ddmt_keeps_sessions_distinct_and_individually_downloadable(client):
    src = upload(client)
    spec = {"model": "posture-no-mag", "device": "cpu",
            "ranges": [{"source": src["id"], "animal": animal, "first": start, "last": start + 79}
                       for animal, start in [("007", 1), ("007", 81), ("../B", 161)]]}
    key = client.post(f"{API}/jobs", json=spec).json()["id"]
    url = f"{API}/jobs/{key}"
    done = wait_for_job(client, url)
    assert done["status"] == "completed", done
    response = client.get(url + "/ethogram")
    assert response.headers["content-type"] == "application/zip"
    assert f"ddmt-{key[:8]}.zip" in response.headers["content-disposition"]
    with ZipFile(BytesIO(response.content)) as archive:
        assert len(set(archive.namelist())) == 3
        for i, name in enumerate(archive.namelist()):
            assert "/" not in name and ".." not in name and name.endswith(".csv")
            data = archive.read(name)
            assert client.get(url + f"/ethogram?session={i}").content == data
            names, rows = parse(data)
            assert names["3"] == "Running" and names["6"] == "Trotting"
            assert rows[0][1] == f"00:00:0{i*4}"
            assert sum(int(row[2]) for row in rows) == 4
    assert client.get(url + "/ethogram?session=3").status_code == 404
    assert client.get(url + "/ethogram?session=-1").status_code == 422


def test_legacy_bouts_beyond_preview_preserve_precision_midnight_and_gaps(client, tmp_path):
    key = "d" * 32
    job = tmp_path / "field/jobs" / key
    outputs = job / "outputs"
    outputs.mkdir(parents=True)
    url = f"{API}/jobs/{key}"
    status = {"id": key, "created": "2026-12-01", "mode": "inference", "status": "completed"}
    write_json(job / "status.json", status)
    labels = ["Foraging", "Watch, listen"]
    times = pd.date_range("2026-12-31 23:59:59.001123456", periods=305, freq="2s")
    table = pd.DataFrame(dict(animal_id="005", session="1/session", start=times,
                              end=times + pd.Timedelta(seconds=1), seconds=1,
                              label=[labels[i % 2] for i in range(len(times))]))
    path = outputs / "bouts.csv"
    table.to_csv(path, index=False)
    result = dict(counts=table.label.value_counts().to_dict(), windows=305, bout_count=305,
                  bouts=[], files=["bouts.csv"])  # No index, classes list or original recordings.
    write_json(job / "result.json", result)
    assert client.get(url).json()["ddmt_codes"]["Foraging"] == 4
    names, rows = parse(client.get(url + "/ethogram").content)
    assert len(rows) == 305
    assert rows[0] == ["31/12/2026", "23:59:59", "1", "4", "0.001123456", "0"]
    assert rows[1][:3] == ["01/01/2027", "00:00:01", "1"]
    assert [names[r[3]] for r in rows] == table.label.tolist()
    table.iloc[:300].to_csv(path, index=False)
    for suffix in ("", "?session=0"):
        assert client.get(url + "/ethogram" + suffix).status_code == 422
    for patch in ({"mode": "training"}, {"status": "failed"}, {"status": "running"}):
        write_json(job / "status.json", {**status, **patch})
        assert client.get(url + "/ethogram").status_code == 409
    write_json(job / "status.json", status)
    for counts in (None, {f"class {i}": 2 for i in range(15)}):
        write_json(job / "result.json", {**result, "counts": counts})
        assert client.get(url).json()["ddmt_error"]
        assert client.get(url + "/ethogram").status_code == 422
        assert client.get(url + "/files/bouts.csv").content == path.read_bytes()
    path.unlink()
    assert client.get(url + "/ethogram").status_code == 404


def test_custom_codes_are_distinct_and_preserve_available_numeric_ids():
    labels = ["2", "10", "Running", "Feeding", "Fast locomotion", "Uncertain"]
    codes = codebook({"counts": dict.fromkeys(labels, 1), "classes": labels})
    assert codes["2"] == 2 and codes["10"] != 10 and codes["Uncertain"] == 10
    assert len(set(codes.values())) == len(labels)
    assert codebook({"counts": {"2": 1, "10": 1}}) == {"2": 2, "10": 10}
    with pytest.raises(ValueError, match="single-line"):
        codebook({"counts": {"A\nB": 1}})
