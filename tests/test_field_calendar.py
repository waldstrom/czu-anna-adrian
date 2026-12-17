"""The initial calendar reports only occupied dates and the contributing files."""
import json

import numpy as np
import pandas as pd
import pytest

from test_field_api import API, client, upload
from validation_studio import recordings
from validation_studio.field_api import Range
from validation_studio.field_calendar import DAY, recording_calendar
from validation_studio.runtime import write_json

MIDNIGHT = pd.Timestamp("2026-02-01")
BASE = MIDNIGHT.value // 1_000_000


def _record(client, name, offsets, signal):
    data = pd.DataFrame(dict(Timestamp=MIDNIGHT + pd.to_timedelta(offsets, unit="ms"),
                             Acc_x=np.sin(np.arange(len(offsets))), Acc_y=1, Acc_z=0,
                             VeDBA=signal, Label=np.where(np.arange(len(offsets)) % 2, "", "Walk")))
    response = client.post(f"{API}/sources", params={"name": name}, content=data.to_csv(index=False).encode())
    assert response.status_code == 200, response.text
    return response.json()


def test_calendar_counts_overlapping_sessions_without_filling_gaps(client, tmp_path):
    # A gap of two hours follows a midnight crossing. Then the logger
    # restarts on the previous date, before jumping to a later month.
    late = 2_000 * 3_600_000
    offsets = np.r_[np.arange(-1000, 1000, 100), 7_200_000 + np.arange(10) * 100,
                    np.arange(-2000, -1000, 100), late + np.arange(10) * 100]
    a = _record(client, "a.csv", offsets, .4)
    b = _record(client, "b.csv", np.arange(0, 2000, 100), .9)
    ranges = [Range(source=s["id"]) for s in (a, b)]
    folder = tmp_path / "field/sources"
    for src in (a, b):
        (folder / src["id"] / "samples.parquet").unlink()
    response = client.post(f"{API}/calendar", json=[r.model_dump() for r in ranges])
    assert response.status_code == 200, response.text
    report = response.json()
    json.dumps(report, allow_nan=False)
    assert report["start"] == BASE - 2000
    assert report["stop"] == BASE + late + 1000
    assert [row["day"] for row in report["days"]] == [BASE - DAY, BASE, BASE + 83 * DAY]
    jan, feb, final = report["days"]
    assert jan["start"] == BASE - 2000 and jan["stop"] == BASE
    assert jan["samples"] == 20 and jan["seconds"] == 2
    assert feb["samples"] == 40 and feb["labelled"] == 20 and feb["seconds"] == 4
    assert feb["start"] == BASE and feb["stop"] == BASE + 7_201_000
    assert feb["sum_ddmt"] == pytest.approx(26.) and feb["peak_ddmt"] == .9
    assert [f["id"] for f in feb["files"]] == [a["group_id"], b["group_id"]]
    assert [f["seconds"] for f in feb["files"]] == [2., 2.]
    assert feb["files"][0]["spans"] == [[BASE, BASE + 1000], [BASE + 7_200_000, BASE + 7_201_000]]
    assert "spans" not in feb["files"][1] and "spans" not in jan["files"][0]
    assert final["start"] == BASE + late and final["seconds"] == 1
    assert len(final["files"]) == 1
    for row in report["days"]:
        query = dict(ranges=[r.model_dump() for r in ranges], start=row["day"],
                     stop=row["day"] + DAY, step=DAY)
        legacy = client.post(f"{API}/timeline", json=query).json()["bins"][0]
        assert legacy == [0, row["samples"], round(row["sum_vedba"] / row["samples"], 7),
                          round(row["peak_vedba"], 7), row["labelled"]]


def test_calendar_manual_row_cuts_match_signal_preview_and_join_split_parts(client, tmp_path, monkeypatch):
    monkeypatch.setattr(recordings, "MAX_ROWS", 125)
    one, two = upload(client)["parts"]  # 20 Hz recording in two 120-row parts
    ranges = [Range(source=one["id"], first=5), Range(source=two["id"], last=80)]
    folder = tmp_path / "field/sources"
    report = recording_calendar(folder, ranges)
    start = pd.Timestamp("2026-01-01").value // 1_000_000
    assert report["start"] == start + 200
    assert report["stop"] == start + 10000
    day, = report["days"]
    assert day["seconds"] == pytest.approx(9.8)
    assert day["samples"] == 98
    assert day["labelled"] == day["sum_ddmt"] == day["peak_ddmt"] == 0
    group, = day["files"]
    assert group["id"] == one["group_id"] == two["group_id"]
    assert group["samples"] == 98
    assert "spans" not in group
    query = dict(ranges=[r.model_dump() for r in ranges], start=start, stop=start + DAY, step=DAY)
    legacy = client.post(f"{API}/timeline", json=query).json()["bins"][0]
    assert legacy == [0, 98, round(group["sum_vedba"] / 98, 7), round(group["peak_vedba"], 7), 0]


def test_calendar_reads_only_minute_indexes_for_two_thousand_continuous_hours(tmp_path):
    # 100 x 20 h at 10 Hz. No raw clock, signal table or upload is present.
    entries = []
    for i in range(100):
        key = f"{i:032x}"
        folder = tmp_path / key
        folder.mkdir()
        t = BASE + i * 20 * 3_600_000
        write_json(folder / "source.json", dict(clock_start=t, clock_end=t + 20 * 3_600_000 - 100,
                   clock_segments=1, median_hz=10, source_rows=720_000, clock_sha256="indexed"))
        minutes = np.zeros((1200, 7))
        minutes[:, 0] = t + np.arange(1200) * 60_000
        minutes[:, 1] = 600
        np.save(folder / "minutes.npy", minutes)
        entries.append(Range(source=key))
    days = recording_calendar(tmp_path, entries)["days"]
    assert len(days) == 84
    assert sum(row["samples"] for row in days) == 72_000_000
    assert sum(row["seconds"] for row in days) == 2_000 * 3600
    assert [item["id"] for item in days[0]["files"]] == [entries[0].source, entries[1].source]
    assert days[-1]["seconds"] == 8 * 3600


def test_manual_cuts_keep_unselected_time_out_of_available_file_spans(client):
    source = _record(client, "cut.csv", np.arange(100) * 100, .08)
    ranges = [dict(source=source["id"], first=a, last=b) for a, b in [(71, 90), (6, 25)]]
    response = client.post(f"{API}/calendar", json=ranges)
    assert response.status_code == 200, response.text
    day, = response.json()["days"]
    file, = day["files"]
    assert day["samples"] == 40 and day["seconds"] == 4
    assert file["spans"] == [[BASE + 500, BASE + 2500], [BASE + 7000, BASE + 9000]]


def test_calendar_rejects_invalid_source_or_row_selections(client, tmp_path):
    folder = tmp_path / "field/sources"
    source = upload(client)
    for ranges in [[], [Range(source="../")], [Range(source="a" * 32)],
                   [Range(source=source["id"], first=2, last=1)],
                   [Range(source=source["id"], last=241)]]:
        response = client.post(f"{API}/calendar", json=[r.model_dump() for r in ranges])
        assert response.status_code == 422
    (folder / source["id"] / "minutes.npy").unlink()
    with pytest.raises(ValueError, match="Re-import"):
        recording_calendar(folder, [Range(source=source["id"])])
