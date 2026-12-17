"""Index original DDMT clocks and annotations without preparing any sensor arrays."""
import numpy as np
import pandas as pd
import pytest

from test_field_api import API, client, upload
from validation_studio import recordings
from validation_studio.field_api import Range, SAMPLE
from validation_studio.field_calendar import DAY, recording_calendar
from validation_studio.field_stream import prepare_stream
from validation_studio.field_timeline import read_clock, recording_profile, time_ranges
from validation_studio.recording_parts import prepare_parts


def _source(tmp_path, path, rate=None, paper=False, start=0, stop=None):
    infos = prepare_parts(path, path.name, tmp_path, rate, paper, start, stop, False, prepare_stream)
    info, = infos
    assert info["deferred"] and "table_sha256" not in info
    folder = tmp_path / info["id"]
    assert not any((folder / f).exists() for f in ("trace.json", "samples.parquet", "samples.csv.gz"))
    return info


def test_ddmt_scan_skips_sensor_decode_and_reproduces_existing_import(tmp_path, monkeypatch):
    baseline, audit = recordings.load_recording(SAMPLE, paper_codes=True)

    def unexpected(*args, **kwargs):
        raise AssertionError("Clock scan attempted sensor preparation")

    monkeypatch.setattr(recordings, "load_recording", unexpected)
    monkeypatch.setattr(recordings, "_grid", unexpected)
    info = _source(tmp_path, SAMPLE, paper=True)
    for name in ("column_mapping", "animals", "ddmt_available", "has_mag", "event_used",
                 "rate_hz", "median_hz", "source_rows", "rows", "sessions", "labelled_rows"):
        assert info[name] == audit[name]
    times, breaks = read_clock(tmp_path / info["id"], info)
    np.testing.assert_array_equal(times, baseline.timestamp.to_numpy("datetime64[ns]").astype("i8"))
    assert not len(breaks)


def test_manual_ranges_use_raw_clocks_and_labels_without_preparing_ignored_rows(tmp_path):
    path = tmp_path / "animals.csv"
    # The first axis is invalid outside the desired subset. Quality checks
    # on sensor values belong to the worker, after applying the selection.
    data = pd.DataFrame(dict(Animal_ID="001", Timestamp=pd.date_range("2026-01-01", periods=60, freq="50ms"),
                             Acc_x=["bad"] * 20 + ["1"] * 40, Acc_y=1, Acc_z=1,
                             Label=["Walk"] * 30 + [""] * 30, **{"Marked event": 2}))
    data.to_csv(path, index=False)
    info = _source(tmp_path / "sources", path)
    assert info["source_rows"] == 60 and info["rows"] == 30
    assert not info["event_used"] and info["animals"] == ["001"]
    folder = tmp_path / "sources"
    selected = [Range(source=info["id"], first=21, last=60)]
    full = [Range(source=info["id"])]
    start = info["clock_start"]
    applied, = time_ranges(folder, [full[0].model_dump()], {"start": start + 1000, "stop": start + 3000})
    assert (applied["first"], applied["last"]) == (21, 60)
    preview = recording_profile(folder, full, start + 1000, start + 3000, 1000, "calculated", preview_signal=True)
    assert preview["samples"] == 20
    assert all(mean == peak == 0 for _, _, mean, peak, _ in preview["bins"])
    with pytest.raises(ValueError, match="Invalid or missing acc_x"):
        recording_profile(folder, full, start, start + 3000, 1000, "calculated", preview_signal=True)
    with pytest.raises(ValueError, match="one hour"):
        recording_profile(folder, full, start, start + DAY, DAY, "calculated", preview_signal=True)
    with pytest.raises(ValueError, match="200,000 samples"):
        recording_profile(folder, full * 65, start, start + 3000, 1000, "calculated", preview_signal=True)
    (folder / info["id"] / "upload.csv").unlink()
    report = recording_calendar(folder, selected)
    day, = report["days"]
    assert report["coverage_only"] and report["deferred"] and day["deferred"]
    assert day["labelled"] == 10 and day["samples"] == 40
    assert day["sum_vedba"] is None and day["peak_ddmt"] is None
    assert day["start"] == start + 1000 and day["stop"] == start + 3000
    assert day["files"][0]["deferred"] and day["files"][0]["sum_vedba"] is None
    wide = recording_profile(folder, full, start, start + DAY, DAY, "calculated")
    assert wide["bins"] == [[0, 60, None, None, 30]] and wide["coverage_only"]
    close = recording_profile(folder, selected, start, start + 3000, 1000, "calculated")
    assert close["bins"] == [[1, 20, None, None, 10], [2, 20, None, None, 0]]


@pytest.mark.parametrize("extension,sep", [("tsv", "\t"), ("csv", ";"), ("txt", ",")])
def test_whole_second_edges_and_event_mapping(tmp_path, extension, sep):
    path = tmp_path / f"recording.{extension}"
    clock = pd.date_range("2025-12-31 23:59:58", periods=50, freq="100ms")
    frame = pd.DataFrame({"Acc_x": "0.1", "Acc_y": 1, "Acc_z": 1, "Date": clock.strftime("%d/%m/%Y"),
                          "Time hh:mm:ss": clock.strftime("%H:%M:%S"), "Category": "",
                          "Marked event": np.where(np.arange(50) % 2, 1, 0)})
    frame.to_csv(path, sep=sep, index=False)
    folder = tmp_path / "sources"
    info = _source(folder, path, start=5, stop=35, paper=True)
    assert info["event_used"] and info["labelled_rows"] == 15
    times, _ = read_clock(folder / info["id"], info)
    np.testing.assert_array_equal(times, clock[5:35].to_numpy("datetime64[ns]").astype("i8"))
    report = recording_calendar(folder, [Range(source=info["id"])])
    assert [r["samples"] for r in report["days"]] == [15, 15]


def test_headerless_col_preserves_absolute_synthetic_clock_and_omits_empty_labels(tmp_path):
    path = tmp_path / "recording.col"
    path.write_text("1\t2\t3\n" * 120)
    directory = tmp_path / ("a" * 32)
    directory.mkdir()
    info = prepare_stream(path, path.name, directory, 10, False, 20, 50, False, source_offset=72_000_000)
    assert info["source_rows"] == 30 and info["clock_start"] == 7_200_002_000
    assert info["clock_end"] == 7_200_004_900 and not info["labelled_rows"]
    assert info["format"] == "DDMT COL" and not (directory / "marked.npy").exists()
    report = recording_profile(tmp_path, [Range(source=directory.name)], info["clock_start"],
                               info["clock_start"] + 3000, 1000, "calculated")
    assert report["bins"] == [[i, 10, None, None, 0] for i in range(3)]


def test_index_rejects_missing_or_inconsistent_clock_format(tmp_path):
    path = tmp_path / "clock.csv"
    path.write_text("Timestamp,Acc_x,Acc_y,Acc_z\n2025-01-01T00:00:00Z,1,2,3\n2025-01-01T00:00:01,1,2,3\n")
    with pytest.raises(ValueError, match="UTC offsets"):
        _source(tmp_path / "sources", path)


def test_clock_only_calendar_and_timeline_api(client):
    info = upload(client, stream=True, start=20, stop=140)
    ranges = [{"source": info["id"], "first": 11, "last": 90}]
    result = client.post(f"{API}/calendar", json=ranges)
    assert result.status_code == 200, result.text
    calendar = result.json()
    start = pd.Timestamp("2026-01-01 00:00:01.500").value // 1_000_000
    assert calendar["coverage_only"] and calendar["days"][0]["samples"] == 80
    assert (calendar["start"], calendar["stop"]) == (start, start + 4000)
    result = client.post(f"{API}/timeline", json=dict(ranges=ranges, start=start, stop=start + 4000, step=1000))
    assert result.status_code == 200, result.text
    assert result.json()["bins"] == [[i, 20, None, None, 0] for i in range(4)]


def test_indexed_decode_uses_verified_clock_and_preserves_plain_ddmt_rows(tmp_path, monkeypatch):
    path = tmp_path / "sensors.csv"
    path.write_text("Animal_ID;Date;Time;Acc_x;Acc_y;Acc_z;VeDBA;Marked event;\n" +
                    "".join(f"001;03/08/2026;10:02:{i//10:02};0,1; {i},01;1;0,05;{i%3};\n" for i in range(40)))
    info = _source(tmp_path / "sources", path, paper=True)
    times, _ = read_clock(tmp_path / "sources" / info["id"], info)
    indexed = times[4:36], np.empty(0, dtype="i8"), info["median_hz"]
    expected, _ = recordings.load_recording(path, start_row=4, stop_row=36, paper_codes=True)

    def unexpected(*args, **kwargs):
        raise AssertionError("A plain verified recording need not reparse the clock or read every field")

    monkeypatch.setattr(recordings, "_strict_rows", unexpected)
    monkeypatch.setattr(pd, "to_datetime", unexpected)
    actual, audit = recordings.load_recording(path, start_row=4, stop_row=36,
                                              indexed_clock=indexed, paper_codes=True)
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    assert audit["animals"] == ["001"] and audit["event_used"]


@pytest.mark.parametrize("row,diagnostic", [
    ("1,2,3", "Row 105 has 3 fields, expected 4"),
    ("1,2,3,Walk,unexpected", "Row 105 has 5 fields, expected 4"),
    ('1,2,3,"Walk', "Check quoting"),
    ('1,2,3,"Walk"junk', "check quoting"),
    ("1,2,3," + "A" * 65536, "64 KiB"),
    ("1,nonsense,3,Walk,", "Invalid or missing acc_y at data row 104"),
])
def test_indexed_decode_preserves_diagnostics(tmp_path, row, diagnostic):
    path = tmp_path / "sensor.csv"
    path.write_text("Acc_x,Acc_y,Acc_z,Category,\n" + "1,2,3,Rest,\n" * 3 + row + "\n" + "1,2,3,Walk,\n" * 16)
    indexed = np.arange(20) * 100_000_000, np.empty(0, dtype="i8"), 10
    with pytest.raises(ValueError, match=diagnostic):
        recordings.load_recording(path, stop_row=20, source_offset=100, indexed_clock=indexed)


def test_quoted_label_survives_indexed_decode(tmp_path):
    path = tmp_path / "labels.csv"
    path.write_text('Acc_x,Acc_y,Acc_z,Category,\n' + '1,2,3,"Walk, fast",\n' * 20)
    indexed = np.arange(20) * 100_000_000, np.empty(0, dtype="i8"), 10
    frame, _ = recordings.load_recording(path, stop_row=20, indexed_clock=indexed)
    assert frame.label.eq("Walk, fast").all()
