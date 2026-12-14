"""Incremental activity, zoom, paging and export must agree on the observation clock."""
import csv
import io
import json

import numpy as np
import pandas as pd
import pytest

from validation_studio import field_activity as activity
from validation_studio.field_batches import Section

ORIGIN = pd.Timestamp("2026-01-01 23:59:57.001123456")


def predictions(n=10, animal="01", session="1/deployment", period=1):
    t = np.arange(n)
    label = np.where(t // period % 2, "Rest", "Walk")
    start = ORIGIN + pd.to_timedelta(t, unit="s")
    return pd.DataFrame(dict(animal_id=animal, session=session,
                             start=start.to_numpy().astype(str), end=(start + np.timedelta64(1,"s")).to_numpy().astype(str),
                             label=label, prediction=label, confidence=t/n, observed="Rest"))


def read_csv(rows):
    return list(csv.DictReader(io.StringIO(b"".join(rows).decode("utf-8"))))


def test_live_snapshot_and_bout_across_batches(tmp_path):
    data = predictions(period=4)
    assert activity.overview(tmp_path) is None
    with activity.ActivityStore(tmp_path) as store:
        assert activity.overview(tmp_path) is None
        store.append(data.iloc[:3])
        assert activity.overview(tmp_path)["revision"] == 1
        partial = activity.detail(tmp_path, 0)
        assert partial["bouts"][0]["seconds"] == 3
        assert partial["counts"] == {"Walk": 3}
        download = activity.export_csv(tmp_path, 0)
        with activity.reader(tmp_path) as db:
            store.append(data.iloc[3:6])
            # The first reader sees a stable snapshot while new readers see
            # the completed update, including the merged bout.
            assert db.execute("SELECT COUNT(*) FROM windows").fetchone()[0] == 3
            assert activity.overview(tmp_path)["windows"] == 6
            assert activity.detail(tmp_path, 0)["bouts"][0]["seconds"] == 4
        assert len(read_csv(download)) == 3
        store.append(data.iloc[6:])
    report = activity.overview(tmp_path)
    assert report["windows"] == 10 and report["revision"] == 3 and report["bout_count"] == 3
    assert report["sessions"][0] == dict(id=0, animal="01", session="1/deployment",
                                          start=ORIGIN.isoformat(), seconds=10, windows=10, bout_count=3)
    page = activity.detail(tmp_path, 0, start=3.6, stop=8)
    assert page["counts"] == {"Walk": 6, "Rest": 4}
    assert page["total"] == 2
    assert [b["seconds"] for b in page["bouts"]] == [4, 4]
    assert page["bouts"][0]["confidence"] == pytest.approx(.15)
    assert page["bouts"][1]["confidence"] == pytest.approx(.55)
    assert page["tracks"][0][:2] == [3., 4.]
    assert page["tracks"][-1][:2] == [7., 8.]
    assert page["bouts"][1]["start"] == "2026-01-02T00:00:01.001123456"
    assert len(read_csv(activity.export_csv(tmp_path, 0, start=3.6, stop=8))) == 5
    json.dumps(page, allow_nan=False)


def test_large_pages_and_filters_do_not_truncate_tracks_or_download(tmp_path):
    frame = predictions(5301)
    frame.loc[5001, ["observed", "label"]] = ["", "Uncertain"]
    frame["observation_status"] = np.where(frame.observed == "", "gap", "matched")
    with activity.ActivityStore(tmp_path) as store:
        store.append(frame.iloc[:2500])
        store.append(frame.iloc[2500:])
    report = activity.detail(tmp_path, 0)
    assert report["total"] == report["bout_count"] == 5301
    assert len(report["bouts"]) == 300
    assert len(report["tracks"]) <= activity.MAX_TRACKS
    assert report["tracks"][-1][1] == 5301
    assert report["resolution"] == 3
    assert report["tracks"][0][2] == ""  # mixed predictions
    assert any(t[5] == "varied" for t in report["tracks"])
    assert len(activity.detail(tmp_path, 0, limit=5000)["bouts"]) == 5000
    page = activity.detail(tmp_path, 0, offset=5000, limit=5000)
    assert page["total"] == 5301 and len(page["bouts"]) == 301
    assert page["bouts"][0]["left"] == 5000
    assert page["bouts"][-1]["right"] == 5301
    panned = activity.detail(tmp_path, 0, start=1, stop=4801)
    assert len(panned["tracks"]) <= activity.MAX_TRACKS
    assert panned["tracks"][0][0] == 1 and panned["tracks"][-1][1] == 4801
    assert activity.detail(tmp_path, 0, label="' OR 1=1")["total"] == 0
    zoom = activity.detail(tmp_path, 0, start=5000, stop=5005, label="Rest")
    assert zoom["total"] == 1 and zoom["bouts"][0]["left"] == 5003
    assert zoom["resolution"] == 1 and len(zoom["tracks"]) == 5
    assert zoom["tracks"][1] == [5001, 5002, "Uncertain", 5001/5301, "", "gap", "Rest"]
    output = read_csv(activity.export_csv(tmp_path, 0))
    assert len(output) == 5301 and output[5001]["label"] == "Uncertain"
    assert output[5001]["observation_status"] == "gap" and output[5001]["observed"] == ""
    assert output[5001]["prediction"] == "Rest"


def test_held_out_windows_preserve_internal_and_edge_gaps_per_animal(tmp_path):
    a = predictions(12, period=12).iloc[[1, 2, 3, 8, 9, 10]]
    b = predictions(12, animal="02", period=12)
    with activity.ActivityStore(tmp_path) as store:
        store.add_extent("01", "1/deployment", ORIGIN.value, ORIGIN.value + 6*activity.SECOND)
        store.add_extent("01", "1/deployment", ORIGIN.value + 6*activity.SECOND, ORIGIN.value + 12*activity.SECOND)
        store.append(pd.concat([a, b]))
    overview = activity.overview(tmp_path)
    assert [s["animal"] for s in overview["sessions"]] == ["01", "02"]
    assert overview["bout_count"] == 3
    page = activity.detail(tmp_path, 0)
    assert page["trace"]["samples"] == []
    assert page["trace"]["seconds"] == 12
    assert [t[0] for t in page["tracks"]] == [1, 2, 3, 8, 9, 10]
    assert [(b["left"], b["right"]) for b in page["bouts"]] == [(1, 4), (8, 11)]
    assert activity.detail(tmp_path, 0, start=4, stop=8)["tracks"] == []
    assert activity.detail(tmp_path, 0, start=4, stop=8)["total"] == 0
    assert activity.detail(tmp_path, 1, start=4, stop=8)["total"] == 1
    assert read_csv(activity.export_csv(tmp_path, 0, start=4, stop=8)) == []


def test_dense_overview_preserves_gaps_and_excludes_offscreen_targets(tmp_path, monkeypatch):
    # Force the multi-resolution path with a small fixture. Include a chunk
    # boundary in the middle of a summary bin.
    monkeypatch.setattr(activity, "MAX_TRACKS", 4)
    frame = predictions(515, period=1000)
    frame.at[0, "observed"] = "Walk"
    frame.at[500, "observed"] = "Walk"
    frame = frame.drop(index=88)
    with activity.ActivityStore(tmp_path) as store:
        store.append(frame.iloc[:103])
        store.append(frame.iloc[103:])
    page = activity.detail(tmp_path, 0, 1, 500)
    assert page["resolution"] == 128
    assert page["tracks"][0] == [1, 128, "", pytest.approx(frame.loc[1:127].confidence.mean()), "", "partial", ""]
    assert page["tracks"][-1][0:2] == [384, 500]
    assert all(t[4:6] == ["Rest", "matched"] for t in page["tracks"][1:])
    assert activity.detail(tmp_path, 0, 87, 90)["resolution"] == 1
    assert len(activity.detail(tmp_path, 0, 87, 90)["tracks"]) == 2


def test_zoom_fetches_original_native_signal_with_all_channel_peaks(tmp_path):
    n = 36000
    stamp = pd.date_range(ORIGIN, periods=n, freq="96ms")
    data = pd.DataFrame(dict(timestamp=stamp, animal_id="01", session="1/deployment",
                             acc_x=0., acc_y=0., acc_z=0., vedba=0.))
    for i, col in enumerate(activity.CHANNELS):
        data.at[17000+i, col] = i+1
    frame = predictions(int(n*.096), period=4000)
    with activity.ActivityStore(tmp_path) as store:
        store.append(frame.iloc[:1728], Section(data.iloc[:18000]))
        store.append(frame.iloc[1728:], Section(data.iloc[18000:]))
    trace = activity.detail(tmp_path, 0)["trace"]
    assert len(trace["samples"]) <= 2400 and len(trace["samples"]) == len(trace["offsets"])
    np.testing.assert_equal(np.max(trace["samples"], axis=0), [1, 2, 3, 4])
    for a, b in ((1632, 1633), (1727, 1729), (3210, 3211)):
        zoom = activity.detail(tmp_path, 0, a, b)["trace"]
        expected = data.loc[(stamp >= ORIGIN+np.timedelta64(a,"s")) & (stamp < ORIGIN+np.timedelta64(b,"s"))]
        np.testing.assert_equal(zoom["samples"], expected[activity.CHANNELS].to_numpy())
        np.testing.assert_allclose(zoom["offsets"], (expected.timestamp-ORIGIN).dt.total_seconds())


def test_invalid_requests_and_legacy_jobs_are_safe(tmp_path):
    assert activity.overview(tmp_path) is None
    with pytest.raises(ValueError):
        activity.detail(tmp_path, 1)
    with activity.ActivityStore(tmp_path) as store:
        store.append(predictions())
    for opts in [dict(limit=0), dict(offset=-1), dict(limit=5001), dict(start=1, stop=1),
                 dict(start=float("nan")), dict(stop=float("inf")), dict(start=10), dict(start=-.5)]:
        with pytest.raises(ValueError):
            activity.detail(tmp_path, 0, **opts)
    with pytest.raises(ValueError):
        activity.export_csv(tmp_path, 10)
    with pytest.raises(ValueError):
        activity.detail(tmp_path, 2**64)


def test_invalid_batch_publishes_no_partial_sessions_or_updates(tmp_path):
    with activity.ActivityStore(tmp_path) as store:
        store.append(predictions(4))
        snapshot = activity.overview(tmp_path)
        with pytest.raises(ValueError, match="Overlapping"):
            store.append(pd.concat([predictions(2, animal="02"), predictions(8).iloc[3:]]))
        assert activity.overview(tmp_path) == snapshot
        store.append(pd.concat([predictions(2, animal="02"), predictions(8).iloc[4:]]))
    result = activity.overview(tmp_path)
    assert result["windows"] == 10 and result["revision"] == 2
    assert [s["id"] for s in result["sessions"]] == [0, 1]
