"""Import tests use generated binary layout fixtures, plus the unmodified study TXT."""
from pathlib import Path
import json
import struct

import numpy as np
import pandas as pd
import pytest

from validation_studio import recordings
from validation_studio.recordings import load_recording, split_text


def test_sample_matches_study_and_forced_grid_is_opt_in():
    path = Path(__file__).resolve().parents[1] / "example_data" / "revision-dataset" / "032_DT1_3.txt"
    data, audit = load_recording(path, paper_codes=True)
    assert audit["animals"] == ["DT1"] and not audit["needs_id"]
    assert audit["has_mag"] and audit["supplied_vedba"]
    assert audit["sampling"] == "native"
    assert audit["rate_hz"] == pytest.approx(9.843131)
    assert audit["median_hz"] == 10
    assert audit["labelled_rows"] == 24702
    assert data.label.value_counts()["Vigilance"] == 15621
    assert len(data) == 46748
    assert data.timestamp.iloc[8] == pd.Timestamp("2019-03-14 14:35:04.111")
    assert np.isfinite(data.vedba).all()
    assert data.acc_x.iloc[0] == .356201
    assert data.vedba.iloc[0] != .052490
    json.dumps(audit, allow_nan=False)
    converted, report = load_recording(path, force_10hz=True)
    assert len(converted) == 47493
    assert report["resampled"] and report["forced_grid"]
    assert (converted.timestamp.diff().dropna() == pd.Timedelta(milliseconds=100)).all()


def test_average_within_band_keeps_real_clock_and_values(tmp_path):
    path = tmp_path / "mixed.csv"
    start = pd.Timestamp("2026-04-11T13:45:53.030")
    times = start + pd.to_timedelta(np.cumsum([0] + [90, 91, 100, 100, 100] * 15), unit="ms")
    pd.DataFrame({"Timestamp": times, "Acc_x": np.arange(len(times)), "Acc_y": 2,
                  "Acc_z": 3, "Animal_ID": "003", "Label": "feed"}).to_csv(path, index=False)
    data, audit = load_recording(path)
    assert list(data.timestamp) == list(times)
    assert data.acc_x.tolist() == list(range(len(times)))
    assert audit["rate_hz"] == pytest.approx(5000 / 481)
    assert audit["median_hz"] == 10 and not audit["resampled"]
    assert audit["animals"] == ["003"] and not audit["has_mag"]


def test_separate_clocks_gaps_and_labels(tmp_path):
    path = tmp_path / "labels.tsv"
    groups = []
    for animal, first, step, value in [("A", 0, 50, 0), ("A", 5000, 50, 2), ("B", 0, 100, 6),
                                       ("C", 0, 200, 9), ("C", 0, 200, 10)]:
        times = pd.Timestamp("2026-01-01") + pd.to_timedelta(first + step * np.arange(41), unit="ms")
        groups.append(pd.DataFrame({"timestamp": times, "animal_id": animal, "Ax": value,
                                    "Ay": 0, "Az": 1, "behavior": f"activity-{value}"}))
    pd.concat(groups).to_csv(path, sep="\t", index=False)
    data, report = load_recording(path)
    assert report["sampling"] == "mixed"
    assert report["sessions"] == 5 and report["resampled_sessions"] == 4
    assert data.groupby("session", sort=False).size().tolist() == [21, 21, 41, 81, 81]
    assert np.allclose(data.acc_x, data.label.str.split("-").str[-1].astype(float))
    assert np.allclose(data.vedba, 0)
    assert data.timestamp.iloc[21] == pd.Timestamp("2026-01-01 00:00:05")


def test_whole_seconds_and_selection_boundaries(tmp_path):
    source = tmp_path / "data.csv"
    source.write_text("Date;Time hh:mm:ss;Acc x;Acc y;Acc z;Marked event;VeDBA\n" + "".join(
        f"09/04/2026;09:22:0{i // 10};0,5;0;1;{i % 2},0;999\n" for i in range(50)))
    data, info = load_recording(source, start_row=4, stop_row=46)
    assert data.timestamp.iloc[0] == pd.Timestamp("2026-04-09 09:22:00.4")
    assert data.timestamp.iloc[-1] == pd.Timestamp("2026-04-09 09:22:04.5")
    assert set(data.label) == {"", "1"} and np.allclose(data.vedba, 0)
    assert info["source_rows"] == 42 and info["labelled_rows"] == 21
    assert any("Approximate" in w for w in info["warnings"])


def test_untimed_col_and_bounds(tmp_path, monkeypatch):
    source = tmp_path / "axes.txt"
    source.write_text("0\t1\t2\n" * 120)
    with pytest.raises(ValueError, match="sampling rate"):
        load_recording(source)
    data, info = load_recording(source, 20, start_row=10, stop_row=40)
    assert len(data) == 15 and info["start"] == "1970-01-01T00:00:00.500000"
    assert info["needs_id"]
    with pytest.raises(ValueError, match="last data row"):
        load_recording(source, 10, stop_row=121)
    monkeypatch.setattr(recordings, "MAX_ROWS", 120)
    with pytest.raises(ValueError, match="conversion"):
        load_recording(source, 5)
    monkeypatch.setattr(recordings, "MAX_FILE_BYTES", 32)
    with pytest.raises(ValueError, match="exceeds"):
        load_recording(source)


@pytest.mark.parametrize("payload,message", [
    ("Acc_x sm,Acc_y,Acc_z\n1,2,3", "original acceleration"),
    ("ax,ay,az,mx,my\n1,2,3,4,5", "magnetometer"),
    ("ax,ay,az\n1,,3", "acc_y"),
    ("ax,ay,az\n1,2,3,4", "fields"),
    ("ax,ay,az,timestamp\n1,2,3,broken", "timestamp"),
    ("ax,ay,az,marked event\n1,2,3,1.1", "Study Marked"),
])
def test_invalid_sensor_text(tmp_path, payload, message):
    path = tmp_path / "recording.csv"
    path.write_text(payload)
    with pytest.raises(ValueError, match=message):
        load_recording(path, paper_codes=True)


def test_binary_rs_profile(tmp_path):
    path = tmp_path / "one.raw"
    n = 50
    axes = np.zeros((10, n), dtype="<i4")
    axes[[0, 1, 2, 3, 4, 5]] = np.array([2048, -2048, 4096, 400, 1200, -1200])[:, None]
    rtc = np.array([np.arange(n) // 10] + [[v] * n for v in [22, 13, 28, 2, 19]], dtype="u1")
    path.write_bytes(struct.pack("<2sI", b"RS", n) + axes.tobytes() + rtc.tobytes() + bytes(8 * n))
    frame, audit = load_recording(path, start_row=4)
    assert audit["has_mag"] and audit["format"] == "DDMT RAW RS"
    assert frame.timestamp.iloc[0] == pd.Timestamp("2019-02-28 13:22:00.4")
    assert frame.mag_z.iloc[0] == -1200 / 4096
    assert frame.acc_y.iloc[0] == -.5
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="binary"):
        load_recording(path)


def test_binary_thumb_spa_explicit_hardware_choice(tmp_path):
    path = tmp_path / "native.txt"
    header = bytearray(1024)
    header[1006:1009] = b"SPA"
    header[602:605] = b"R08"
    for sector in range(2):
        block = bytearray(512)
        block[:6] = bytes([38 * sector // 10, 27, 14, 3, 6, 26])
        for i in range(38):
            at = 12 + i * 13
            struct.pack_into("<hhh", block, at, -4096, 2048, -1024)
            struct.pack_into(">hhhB", block, at + 6, 1100, 2200, -550, (38 * sector + i) // 10)
        header.extend(block)
    path.write_bytes(header)
    with pytest.raises(ValueError, match="Confirm Thumb"):
        load_recording(path)
    data, audit = load_recording(path, rate_hz=10, thumb=True)
    assert audit["has_mag"] and len(data) == 76
    assert data.timestamp.iloc[-1] == pd.Timestamp("2026-06-03 14:27:07.5")
    assert np.allclose(data[recordings.ACC].iloc[0], [-.5, 1, -.25], atol=.001)
    assert np.allclose(data[recordings.MAG].iloc[0], [-1, .5, -.25])
    header[-1] = 1
    path.write_bytes(header)
    with pytest.raises(ValueError, match="reset"):
        load_recording(path, thumb=True)


def test_binary_accel_no_mag(tmp_path):
    path = tmp_path / "source_accel_binary_1.bin"
    data = np.zeros((60, 10), dtype="<f4")
    data[:, :3] = (0, .25, -1)
    path.write_bytes(struct.pack("<ii", len(data), 10) + data.tobytes())
    frame, audit = load_recording(path, 10)
    assert not audit["has_mag"] and len(frame) == 60
    assert frame.acc_z.iloc[0] == -1
    assert any("Synthetic" in w for w in audit["warnings"])


def test_split_text_is_lossless_and_refuses_overwrite(tmp_path):
    path = tmp_path / "large.txt"
    header = b"Ax,Ay,Az\r\n"
    path.write_bytes(header + b"1,2,3\r\n" * 13)
    out = tmp_path / "parts"
    split_text(path, out, rows=5)
    parts = sorted(out.glob("*.txt"))
    assert [len(load_recording(p, 10)[0]) for p in parts] == [5, 5, 3]
    assert header + b"".join(p.read_bytes()[len(header):] for p in parts) == path.read_bytes()
    with pytest.raises(FileExistsError):
        split_text(path, out)


def test_preserve_jitter_by_average_and_do_not_filter_across_ranges(tmp_path):
    source = tmp_path / "source.csv"
    # Mean 10.2041 Hz with a 12.5 Hz reciprocal median interval.
    times = np.cumsum([0] + [80, 80, 80, 125, 125] * 20)
    frame = pd.DataFrame({"Timestamp": pd.Timestamp("2019-05-01") + pd.to_timedelta(times, unit="ms"),
                          "accX": np.arange(len(times)), "accY": 1, "accZ": 0})
    frame.to_csv(source, index=False)
    data, audit = load_recording(source)
    assert audit["rate_hz"] == pytest.approx(1000 / 98)
    assert audit["median_hz"] == 12.5
    assert not audit["resampled"]
    np.testing.assert_array_equal(data.timestamp, frame.Timestamp)
    # Whole-file anti-alias filtering would leak large values across the boundary.
    frame["Timestamp"] = pd.date_range("2019-05-01", periods=len(frame), freq="50ms")
    frame["accX"] = np.where(frame.index < 50, 0, 500)
    frame.to_csv(source, index=False)
    data, audit = load_recording(source, stop_row=50)
    assert audit["resampled"]
    np.testing.assert_array_equal(data.acc_x, 0)


def test_utc_offsets_and_time_boundaries(tmp_path):
    path = tmp_path / "precise.txt"
    header = "Timestamp,Ax,Ay,Az\n"
    row = "2026-03-02T08:56:00.{:03d}+02:00,1,0,0\n"
    path.write_text(header + "".join(row.format(i) for i in [0, 100, 100, 200, 400, 500]))
    result, audit = load_recording(path)
    assert audit["sessions"] == 3
    assert result.timestamp.iloc[0] == pd.Timestamp("2026-03-02 06:56:00")
    assert any("UTC" in w for w in audit["warnings"])


def test_reject_near_exhausted_memory(tmp_path, monkeypatch):
    from types import SimpleNamespace

    source = tmp_path / "data.csv"
    source.write_text("Ax,Ay,Az\n0,1,0\n0,1,0\n")
    monkeypatch.setattr(recordings.psutil, "virtual_memory", lambda: SimpleNamespace(available=512))
    with pytest.raises(ValueError, match="RAM"):
        load_recording(source, 10)
