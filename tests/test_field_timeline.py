"""Pre-inference browsing and replay use original sensor clocks and half-open times."""
from io import BytesIO

import numpy as np
import pandas as pd

from test_field_api import API, client, upload, wait_for_job
from validation_studio import field_jobs, recordings
from validation_studio.runtime import write_json

ORIGIN = pd.Timestamp("2026-01-01")
BASE = ORIGIN.value // 1_000_000


def _run(client, ranges, start, stop):
    interval = {"start": start, "stop": stop}
    response = client.post(f"{API}/jobs", json={"model": "posture-no-mag-6", "device": "cpu",
                                                "ranges": ranges, "interval": interval})
    assert response.status_code == 200, response.text
    url = f"{API}/jobs/" + response.json()["id"]
    job = wait_for_job(client, url)
    assert job["status"] == "completed", job.get("console")
    assert job["interval"] == job["result"]["interval"] == interval
    assert client.get(f"{API}/history").json()["jobs"][0]["interval"] == interval
    request = client.get(url + "/files/request.json").json()
    assert request["options"]["interval"] == interval
    assert [s["source"] for s in request["selection"]] == [s["source"] for s in ranges]
    predictions = pd.read_csv(BytesIO(client.get(url + "/files/predictions.csv").content))
    assert pd.to_datetime(predictions.start).min() >= pd.Timestamp(start, unit="ms")
    assert pd.to_datetime(predictions.end).max() <= pd.Timestamp(stop, unit="ms")
    return client.get(url + "/files/provenance.json").json()["ranges"], predictions


def test_browse_long_gap_without_loading_unrelated_samples(client, tmp_path):
    # The two short sessions span 2,000 hours on the logger clock.
    hours = 2_000
    payload = pd.DataFrame(dict(Timestamp=ORIGIN + pd.to_timedelta(
        np.r_[np.arange(20), hours * 36000 + np.arange(20)] * 100, unit="ms"),
        Acc_x=np.arange(40), Acc_y=1, Acc_z=0, VeDBA=[.25] * 20 + [.75] * 20,
        Label=["Walk"] * 20 + [""] * 20)).to_csv(index=False).encode()
    src = client.post(f"{API}/sources?name=gap.csv", content=payload).json()
    assert src["clock_segments"] == 2
    path = tmp_path / "field/sources" / src["id"] / "samples.parquet"
    late = BASE + hours * 3_600_000
    query = dict(ranges=[dict(source=src["id"])], start=BASE, stop=late + 3_600_000,
                 step=3_600_000, vedba_source="ddmt")
    overview = f"{API}/timeline"
    chosen = [{"source": src["id"], "first": 21, "last": 40}]
    assert client.post(overview + "/bounds", json=chosen).json() == dict(start=late, stop=late + 2000)
    chosen[0]["last"] = 41
    assert client.post(overview + "/bounds", json=chosen).status_code == 422
    close = client.post(overview, json={**query, "start": late, "stop": late + 2000, "step": 1000})
    assert close.json()["bins"] == [[0, 10, .75, .75, 0], [1, 10, .75, .75, 0]]
    assert client.post(overview, json={**query, "step": 1000}).status_code == 422
    # The aligned overview is served entirely from the minute summary.
    path.unlink()
    wide = client.post(overview, json=query)
    assert wide.json()["bins"] == [[0, 20, .25, .25, 20], [hours, 20, .75, .75, 0]]
    empty = client.post(overview, json={**query, "start": late + 3000, "step": 5000})
    assert empty.json()["samples"] == 0


def test_partial_seam_resampling_and_time_request_replay(client, tmp_path, monkeypatch):
    monkeypatch.setattr(recordings, "MAX_ROWS", 125)
    first, second = upload(client)["parts"]  # 2 × 120 original rows at 20 Hz
    ranges = [{"source": s["id"], "animal": "A"} for s in (first, second)]
    # A 3.8 s tail + 3.3 s head provide seven full windows only on a shared grid.
    selected, pred = _run(client, ranges, BASE + 2200, BASE + 9290)
    assert [(r["first"], r["last"]) for r in selected] == [(45, 120), (1, 66)]
    assert len(pred) == 7 and pred.session.nunique() == 1
    assert pd.to_datetime(pred.start).iloc[0] == ORIGIN + pd.Timedelta(milliseconds=2200)
    # The final raw sample at 5.95 s is absent from part 1's prepared 10 Hz table.
    selected, pred = _run(client, ranges, BASE + 5950, BASE + 7950)
    assert selected[0]["applied"]["source_rows"] == 1
    assert len(pred) == 2 and pd.Timestamp(pred.start.iloc[0]) == ORIGIN + pd.Timedelta(milliseconds=5950)
    # A selection entirely within part 2 must not read part 1's clock or samples.
    outside = tmp_path / "field/sources" / first["id"]
    for name in ("clock.npy", "samples.parquet"):
        (outside / name).unlink()
    selected, pred = _run(client, ranges, BASE + 7000, BASE + 9990)
    assert len(selected) == 1 and selected[0]["source"] == second["id"]
    # A final inferred interval of 100 ms would otherwise spill over by 10 ms.
    assert len(pred) == 2


def test_single_row_on_either_side_of_a_part_cut_preserves_ddmt_clock(client, monkeypatch):
    monkeypatch.setattr(recordings, "MAX_ROWS", 120)
    # A crop this short cannot independently infer Hz from repeated whole seconds.
    ticks = np.arange(240)
    data = pd.DataFrame(dict(Timestamp=ORIGIN + pd.to_timedelta(ticks // 10, unit="s"),
                             Acc_x=ticks, Acc_y=1, Acc_z=0)).to_csv(index=False).encode()
    parts = client.post(f"{API}/sources?name=whole.csv", content=data).json()["parts"]
    ranges = [{"source": s["id"]} for s in parts]
    profile = client.post(f"{API}/timeline", json={"ranges": [{**ranges[0], "first": 102}],
        "start": BASE + 10000, "stop": BASE + 12000, "step": 1000})
    assert [b[1] for b in profile.json()["bins"]] == [9, 10]
    for start, counts in [(11900, [1, 19]), (10100, [19, 1])]:
        selected, pred = _run(client, ranges, BASE + start, BASE + start + 2000)
        assert [r["applied"]["rows"] for r in selected] == counts
        assert len(pred) == 2 and pred.session.nunique() == 1
        assert pd.Timestamp(pred.start.iloc[0]) == ORIGIN + pd.Timedelta(milliseconds=start)


def test_clockless_file_slice_keeps_absolute_origin_and_manual_row_limits(client):
    offset = 72_000_000
    params = dict(name="untimed.csv", slice_offset=offset, slice_size=5_000_000_000,
                  slice_modified=123456789, rate=10)
    data = pd.DataFrame(dict(Acc_x=np.arange(100), Acc_y=1, Acc_z=0)).to_csv(index=False).encode()
    response = client.post(f"{API}/sources", content=data, params=params)
    assert response.status_code == 200, response.text
    src = response.json()
    assert src["source_start"] == src["raw_offset"] == offset
    assert src["original_bytes"] == params["slice_size"]
    assert src["file_slice"]["modified_ms"] == params["slice_modified"]
    start = offset * 100
    assert src["clock_start"] == start
    ranges = [dict(source=src["id"], first=21, last=85)]
    selected, pred = _run(client, ranges, start + 1000, start + 6500)
    assert (selected[0]["first"], selected[0]["last"]) == (21, 65)
    assert pd.to_datetime(pred.start).min() == pd.Timestamp(start + 2000, unit="ms")
    assert len(pred) == 4


def test_invalid_or_missing_clock_never_launches_an_unbounded_job(client, tmp_path):
    src = upload(client)
    folder = tmp_path / "field/sources" / src["id"]

    def reject(begin, end):
        response = client.post(f"{API}/jobs", json={"model": "posture-no-mag-6",
            "ranges": [{"source": src["id"]}], "interval": {"start": BASE + begin, "stop": BASE + end}})
        assert response.status_code == 422, response.text
        return response.json()["detail"]

    assert "second" in reject(0, 999)
    assert "No continuous samples" in reject(13_000, 20_000)
    (folder / "clock.npy").write_bytes(b"corrupt")
    assert "index" in reject(1000, 5000)
    src.pop("clock_sha256")
    write_json(folder / "source.json", src)
    assert "Re-import" in reject(1000, 5000)
    assert client.get(f"{API}/history").json()["jobs"] == []


def test_crop_at_a_known_gap_never_interpolates_between_sessions(client, tmp_path):
    ticks = np.r_[0:10, 19:29]
    data = pd.DataFrame(dict(Timestamp=ORIGIN + pd.to_timedelta(ticks * 100, unit="ms"),
                             Acc_x=ticks, Acc_y=1, Acc_z=0)).to_csv(index=False).encode()
    src = client.post(f"{API}/sources?name=gap.csv", content=data).json()
    assert src["clock_segments"] == 2
    # The two edge rows are 1 s apart. Re-estimating cadence from just
    # that pair would turn a known gap into 11 synthetic measurements.
    ranges = [dict(source=src["id"], first=10, last=11)]
    timeline = client.post(f"{API}/timeline", json=dict(
        ranges=ranges, start=BASE, stop=BASE + 3000, step=1000))
    assert timeline.json()["samples"] == 2
    request = dict(model="posture-no-mag-6", ranges=[dict(source=src["id"])],
                   interval=dict(start=BASE + 900, stop=BASE + 2000))
    rejected = client.post(f"{API}/jobs", json=request)
    assert rejected.status_code == 422 and "No continuous samples" in rejected.text
    selected, pred = _run(client, request["ranges"], BASE + 900, BASE + 2900)
    assert selected[0]["applied"]["sessions"] == 2
    assert len(pred) == 1 and pd.Timestamp(pred.start.iat[0]) == ORIGIN + pd.Timedelta(milliseconds=1900)
    (tmp_path / "field/sources" / src["id"] / "breaks.npy").unlink()
    rejected = client.post(f"{API}/jobs", json=request)
    assert rejected.status_code == 422 and "index" in rejected.text


def test_unlabelled_crop_keeps_text_mapping_in_preview_and_inference(client):
    data = pd.DataFrame(dict(Timestamp=pd.date_range(ORIGIN, periods=30, freq="100ms"),
                             Acc_x=np.arange(30), Acc_y=1, Acc_z=0, Label=["Walk"] + [""] * 29,
                             **{"Marked event": 1})).to_csv(index=False).encode()
    src = client.post(f"{API}/sources?name=labels.csv", content=data).json()
    assert src["labelled_rows"] == 1 and not src["event_used"]
    timeline = client.post(f"{API}/timeline", json=dict(
        ranges=[dict(source=src["id"], first=11)], start=BASE, stop=BASE + 3000, step=1000))
    assert timeline.json()["labelled"] == 0
    selected, pred = _run(client, [dict(source=src["id"])], BASE + 1000, BASE + 3000)
    applied = selected[0]["applied"]
    assert len(pred) == 2 and applied["labelled_rows"] == 0
    assert applied["column_mapping"] == src["column_mapping"]


def test_full_upload_and_browser_slice_cannot_double_count_source_rows(client, tmp_path):
    data = pd.DataFrame(dict(Acc_x=np.arange(100), Acc_y=1, Acc_z=0))
    body = data.to_csv(index=False).encode()
    params = dict(name="raw.csv", rate=10)
    full = client.post(f"{API}/sources", content=body, params=params).json()
    clip = client.post(f"{API}/sources", content=data.iloc[50:].to_csv(index=False).encode(),
                       params=dict(**params, slice_offset=50, slice_size=len(body), slice_modified=10)).json()
    assert full["sha256"] != clip["sha256"]
    ranges = [dict(source=full["id"], first=1, last=51), dict(source=clip["id"], first=1)]
    for entries in (ranges, ranges[::-1]):
        response = client.post(f"{API}/jobs", json=dict(model="posture-no-mag-6", ranges=entries))
        assert response.status_code == 422 and "overlap" in response.text
    ranges[0]["last"] = 50
    assert len(field_jobs.selections(tmp_path / "field/sources", ranges, inference=True)) == 2
