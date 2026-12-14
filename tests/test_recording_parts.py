"""Test the same private copies, part metadata and replay used by the app."""
import struct

import numpy as np
import pandas as pd
import pytest

from validation_studio import recording_parts, recordings
from validation_studio.field_api import prepare
from validation_studio.field_batches import sections
from validation_studio.field_jobs import frames, selections
from validation_studio.recording_parts import prepare_parts
from validation_studio.runtime import digest, read_json


def _import(path, *, rate=None, start=0, stop=None, thumb=False):
    sources = path.parent / "sources"
    infos = prepare_parts(path, "project/animal/001" + path.suffix, sources,
                          rate, False, start, stop, thumb, prepare, source_sha256=digest(path))
    assert {item["sha256"] for item in infos} == {digest(path)}
    assert len({item["group_id"] for item in infos}) == 1
    assert [item["part_index"] for item in infos] == list(range(1, len(infos) + 1))
    rows = start
    for item in infos:
        root = sources / item["id"]
        assert read_json(root / "source.json") == item
        assert item["part_count"] == len(infos)
        assert item["source_start"] == rows == item["start_row"]
        assert item["source_rows"] <= recordings.MAX_ROWS and item["rows"] <= recordings.MAX_ROWS
        rows += item["source_rows"]
        raw = root / ("upload" + path.suffix)
        assert raw.stat().st_size <= recordings.MAX_FILE_BYTES
        assert item["raw_sha256"] == digest(raw)
    return sources, infos


def _continuous(folder, infos):
    select = selections(folder, [dict(source=r["id"], animal="", first=1, last=None) for r in infos])
    return list(sections(frames(folder, select, print), print))


def test_small_file_keeps_original_and_single_range(tmp_path):
    path = tmp_path / "upload.col"
    path.write_bytes(b"1\t2\t3\n" * 134)
    directory, infos = _import(path, rate=10, start=14)
    info, = infos
    assert info["source_stop"] is None and info["source_rows"] == 120
    assert info["raw_sha256"] == info["sha256"] and info["local_start"] == 14
    assert info["animals"] == ["project/animal/001"]
    assert not (directory / "project").exists()
    assert info["start"] == "1970-01-01T00:00:01.400000"


def test_text_byte_limit_and_selected_range_replay(tmp_path, monkeypatch):
    path = tmp_path / "upload.csv"
    rows = 5002
    # Include a short final line without a newline, Windows endings and a BOM.
    raw = pd.DataFrame({"Timestamp": pd.date_range("2025-05-04", periods=rows, freq="96ms"),
                        "Animal_ID": "002", "ax": np.arange(rows), "ay": 0, "az": 1})
    path.write_text(raw.to_csv(index=False, lineterminator="\r\n").rstrip(), encoding="utf-8-sig", newline="")
    monkeypatch.setattr(recordings, "MAX_FILE_BYTES", 64000)
    folder, infos = _import(path, start=203, stop=rows)
    assert len(infos) >= 3
    original, = _continuous(folder, infos)
    assert original.data.acc_x.tolist() == list(range(203, rows))
    assert original.data.timestamp.tolist() == raw.Timestamp.iloc[203:].tolist()
    assert original.data.animal_id.unique().tolist() == ["002"]
    info = infos[1]
    choice = selections(folder, [dict(source=info["id"], animal="Second", first=3, last=97)])
    sub, = list(frames(folder, choice, print))
    assert sub.animal_id.unique().tolist() == ["Second"]
    assert sub.acc_x.iloc[0] == info["source_start"] + 2
    assert len(sub) == 95
    with pytest.raises(ValueError, match="overlap"):
        selections(folder, [dict(source=info["id"], animal="", first=1)] * 2)


def test_late_selection_keeps_absolute_positions_and_reports_progress(tmp_path, monkeypatch):
    # Exercise sparse index blocks with no retained offsets at either end.
    path = tmp_path / "upload.csv"
    start, stop = 27043, 30101
    with path.open("wb") as stream:
        stream.write(b"Ax,Ay,Az,Category,Notes\r\n")
        for i in range(62000):
            stream.write(f"{i},1,0,Walk,{'x' * 40}\r\n".encode())
    monkeypatch.setattr(recordings, "MAX_FILE_BYTES", 70000)
    reports = []
    directory = tmp_path / "sources"
    parts = prepare_parts(path, path.name, directory, 10, False, start, stop,
                          False, prepare, progress=reports.append)
    index = [p["indexed_bytes"] for p in reports if "indexed_bytes" in p]
    assert len(index) > 1 and index == sorted(index) and index[-1] == path.stat().st_size
    prepared = [p for p in reports if "rows" in p]
    assert len(parts) > 1
    assert [p["parts"] for p in prepared] == list(range(len(parts) + 1))
    assert prepared[-1]["rows"] == prepared[-1]["total_rows"] == stop - start
    assert sum(p["labelled_rows"] for p in parts) == stop - start
    original, = _continuous(directory, parts)
    assert original.data.acc_x.tolist() == list(range(start, stop))


def test_automatic_upsample_split_bridges_continuous_input_only(tmp_path, monkeypatch):
    path = tmp_path / "upload.col"
    path.write_text("".join(f"{i}\t0\t1\n" for i in range(174)))
    full, _ = recordings.load_recording(path, 5, start_row=3)
    monkeypatch.setattr(recordings, "MAX_ROWS", 60)
    folder, infos = _import(path, rate=5, start=3)
    assert len(infos) >= 6
    combined, = _continuous(folder, infos)
    assert combined.data.timestamp.tolist() == full.timestamp.tolist()
    np.testing.assert_allclose(combined.data.acc_x, full.acc_x)
    assert len(_continuous(folder, [infos[0], infos[2]])) == 2
    choice = selections(folder, [dict(source=infos[-1]["id"], animal="", first=3, last=12)])
    sub, = list(frames(folder, choice, print))
    assert sub.timestamp.iloc[0].value == (infos[-1]["source_start"] + 2) * 200_000_000


def test_low_rate_without_declared_frequency_retries(tmp_path, monkeypatch):
    path = tmp_path / "upload.csv"
    pd.DataFrame({"timestamp": pd.date_range("2026-03-03", periods=95, freq="1s"),
                  "ax": 1, "ay": 0, "az": 0}).to_csv(path, index=False)
    monkeypatch.setattr(recordings, "MAX_ROWS", 100)
    folder, infos = _import(path)
    assert len(infos) == 10
    combined, = _continuous(folder, infos)
    assert len(combined.data) == 941


@pytest.mark.parametrize("profile", ["RS", "SPA", "accel"])
def test_supported_binary_profiles_preserve_time_and_sensor_order(tmp_path, monkeypatch, profile):
    n = 380
    rate = 10
    if profile == "RS":
        path = tmp_path / "upload.raw"
        axes = np.zeros((10, n), dtype="<i4")
        axes[0] = np.arange(n)
        rtc = np.array([np.arange(n) // 10] + [[v] * n for v in [22, 13, 28, 2, 19]], dtype="u1")
        path.write_bytes(struct.pack("<2sI", b"RS", n) + axes.tobytes() + rtc.tobytes() + bytes(8 * n))
    elif profile == "SPA":
        path = tmp_path / "upload.txt"
        payload = bytearray(1024)
        payload[1006:1009] = b"SPA"
        payload[602:605] = b"R08"
        for sector in range(n // 38):
            block = bytearray(512)
            block[:6] = bytes([38 * sector // 10, 27, 14, 3, 6, 26])
            for i in range(38):
                value = sector * 38 + i
                struct.pack_into("<hhh", block, 12 + i * 13, 0, -value, 0)
                block[24 + i * 13] = value // 10
            payload.extend(block)
        path.write_bytes(payload)
    else:
        path = tmp_path / "upload.bin"
        values = np.zeros((n, 10), dtype="<f4")
        values[:, 0] = np.arange(n)
        path.write_bytes(struct.pack("<ii", n, 10) + values.tobytes())
    original, _ = recordings.load_recording(path, rate, start_row=4, stop_row=365, thumb=True)
    monkeypatch.setattr(recordings, "MAX_ROWS", 80)
    monkeypatch.setattr(recording_parts, "CLOCK_ROWS", 12)
    folder, infos = _import(path, rate=rate, start=4, stop=365, thumb=True)
    assert len(infos) == 5 and infos[1]["raw_offset"] > 0
    combined, = _continuous(folder, infos)
    assert combined.data.timestamp.tolist() == original.timestamp.tolist()
    np.testing.assert_allclose(combined.data.acc_x, original.acc_x)


def test_failure_in_later_block_rolls_back_all_parts(tmp_path, monkeypatch):
    path = tmp_path / "upload.csv"
    path.write_text("Ax,Ay,Az\n" + "1,2,3\n" * 80 + "x,0,1\n")
    monkeypatch.setattr(recordings, "MAX_ROWS", 32)
    with pytest.raises(ValueError, match="Invalid or missing"):
        _import(path, rate=10)
    assert not list((tmp_path / "sources").iterdir())
    assert not list(tmp_path.glob(".preparing-*"))


def test_prepared_job_limit_rolls_back(tmp_path, monkeypatch):
    path = tmp_path / "upload.col"
    path.write_text("1\t2\t3\n" * 51)
    monkeypatch.setattr(recording_parts, "MAX_PREPARED_ROWS", 50)
    with pytest.raises(ValueError, match="50 prepared"):
        _import(path, rate=10)
    assert not list((tmp_path / "sources").iterdir())


def test_downsampling_clock_stays_regular_across_uneven_parts(tmp_path, monkeypatch):
    path = tmp_path / "upload.col"
    path.write_text("1\t0\t0\n" * 124)
    monkeypatch.setattr(recordings, "MAX_ROWS", 56)
    folder, infos = _import(path, rate=40, start=1)
    combined, = _continuous(folder, infos)
    assert len(combined.data) == 31
    np.testing.assert_array_equal(np.diff(combined.data.timestamp.values), np.timedelta64(100, "ms"))
