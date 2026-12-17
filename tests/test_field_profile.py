"""The calendar must reproduce complete one-second predictions on the logger clock."""
from collections import Counter
import json
import sqlite3

import numpy as np
import pandas as pd
import pytest

from test_field_activity import ORIGIN, predictions
from validation_studio import field_activity as activity


def test_calendar_midnight_gaps_overlapping_sessions_and_uncertainty(tmp_path):
    midnight = pd.Timestamp("2026-01-02").value // 1_000_000
    data = predictions(12).iloc[[0, 1, 2, 3, 4, 7, 8]]
    data["observation_status"] = "matched"
    data.loc[0, "label"] = "Uncertain"  # Raw Walk disagrees with Rest.
    data.loc[2, ["observation_status", "observed"]] = ["gap", ""]
    with activity.ActivityStore(tmp_path) as store:
        store.append(data.iloc[:4])
        store.append(data.iloc[4:])
        store.append(predictions(2, animal="02"))
    report = activity.profile(tmp_path, 0, midnight - 3000, midnight + 6000, 3000)
    assert report["bins"] == [
        [0, 3, "Rest", 1/3, pytest.approx(1/12), 2, 1, {"Uncertain": 1, "Rest": 1, "Walk": 1}],
        [1, 2, "Rest", .5, pytest.approx(3.5/12), 2, 1, {"Rest": 1, "Walk": 1}],
        [2, 2, "Rest", .5, pytest.approx(7.5/12), 2, 1, {"Rest": 1, "Walk": 1}],
    ]
    assert report["counts"] == {"Uncertain": 1, "Rest": 3, "Walk": 3}
    assert report["matched"] == 6 and report["disagree"] == 3
    total = activity.profile(tmp_path, None, midnight - 3000, midnight + 6000, 1000)
    assert total["windows"] == 9 and total["matched"] == 8 and total["disagree"] == 4
    assert [row[:2] for row in total["bins"]] == [[0, 2], [1, 2], [2, 1], [3, 1], [4, 1], [7, 1], [8, 1]]
    assert total["revision"] == 3
    assert activity.profile(tmp_path, 0, midnight, midnight + 1, 1000)["windows"] == 0
    # The first window after midnight starts exactly 1.123456 ms after the hour.
    assert activity.profile(tmp_path, 0, midnight + 1, midnight + 2, 1000)["windows"] == 1
    json.dumps(total, allow_nan=False)


@pytest.mark.parametrize("before_epoch", [False, True])
def test_five_minute_index_and_legacy_scan_agree_on_non_aligned_bins(tmp_path, before_epoch):
    data = predictions(5_400, period=37).drop(index=[13, 300, 301, 302, 2567, 5001])
    if before_epoch:
        for name in ("start", "end"):
            data[name] = pd.to_datetime(data[name]) - ORIGIN + pd.Timestamp("1969-12-31 23:30:00.003")
    times = pd.to_datetime(data.start).astype("int64").to_numpy()
    start = times[0] // 1_000_000
    whole = start - start % 300_000
    ranges = [(whole, whole + 6_000_000, 300_000), (start + 122, start + 4_377_005, 987_654)]
    with activity.ActivityStore(tmp_path) as store:
        for part in (data.iloc[:23], data.iloc[23:408], data.iloc[408:]):
            store.append(part)
    indexed = [activity.profile(tmp_path, None, *args) for args in ranges]
    with sqlite3.connect(tmp_path / activity.DATABASE) as db:
        db.execute("DROP TABLE calendar")
    for report, (a, b, step) in zip(indexed, ranges):
        legacy = activity.profile(tmp_path, None, a, b, step)
        assert legacy["counts"] == report["counts"]
        assert len(legacy["bins"]) == len(report["bins"])
        for cell, old in zip(report["bins"], legacy["bins"]):
            i, n, _, _, confidence, matched, disagree, counts = cell
            left = a + i * step
            selected = data[(times >= left * 1_000_000) & (times < min(left + step, b) * 1_000_000)]
            assert n == matched == len(selected)
            assert counts == Counter(selected.label)
            assert confidence == pytest.approx(selected.confidence.mean())
            assert disagree == (selected.observed != selected.prediction).sum()
            assert old[:4] == cell[:4] and old[4] == pytest.approx(confidence) and old[5:] == cell[5:]


def test_profile_limits_and_empty_ranges(tmp_path):
    with activity.ActivityStore(tmp_path) as store:
        store.append(predictions())
    empty = activity.profile(tmp_path, None, 0, 2_400_000, 1000)
    assert empty["bins"] == [] and empty["counts"] == {} and empty["windows"] == 0
    for args in [(1, 0, 1, 1000), (-1, 0, 1, 1000), (0, 100, 100, 1000), (0, 0, 1, 999),
                 (0, 0, 2_400_001, 1000), (None, 0, 2**64, 2**64)]:
        with pytest.raises(ValueError):
            activity.profile(tmp_path, *args)


def test_bounded_curve_preserves_early_and_late_extrema_in_all_channels():
    data = np.zeros(190_000, dtype=activity.SAMPLE)
    data["ns"] = np.arange(len(data)) * 100_000_000
    for i in range(4):
        data["values"][10 + i, i] = 100 + i
        data["values"][-10 - i, i] = -100 - i
    data["values"][0] = 999
    data["values"][-1] = -999
    left, right = int(data["ns"][1]), int(data["ns"][-1])
    blocks = ((data[i:i + 16384].tobytes(),) for i in range(0, len(data), 16384))
    out = activity._trace_samples(blocks, left, right)
    assert len(out) <= 2400 and (np.diff(out["ns"]) > 0).all()
    assert out["ns"][0] == left and out["ns"][-1] == data["ns"][-2]
    np.testing.assert_array_equal(out["values"].max(axis=0), np.arange(100, 104))
    np.testing.assert_array_equal(out["values"].min(axis=0), -np.arange(100, 104))


def test_profile_endpoint_exposes_completed_inference_only(tmp_path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from validation_studio import field_api
    from validation_studio.runtime import write_json

    desktop = field_api.Desktop(tmp_path)
    job = desktop.current = desktop.jobs / ("a" * 32)
    write_json(job / "activity.json", dict(windows=10, classes=["Walk", "Rest"]))
    with activity.ActivityStore(job) as store:
        store.append(predictions())
    app = FastAPI()
    app.include_router(field_api.router(desktop))
    url = f"/api/field/jobs/{job.name}/profile"
    start = ORIGIN.value // 1_000_000
    params = dict(start=start, stop=start + 10_000, step=5000)
    with TestClient(app) as client:
        for mode, status in [("inference", "running"), ("training", "completed")]:
            write_json(job / "status.json", dict(id=job.name, mode=mode, status=status))
            assert client.get(url, params=params).status_code == 409
        write_json(job / "status.json", dict(id=job.name, mode="inference", status="completed"))
        result = client.get(url, params=params).json()
        assert result["counts"] == {"Walk": 5, "Rest": 5}
        assert result["bins"][0][7] == {"Walk": 3, "Rest": 2}
        assert client.get(url, params=dict(params, session=0)).json()["bins"] == result["bins"]
        assert client.get(url, params=dict(params, session=1)).status_code == 422
