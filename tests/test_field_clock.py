"""Whole-second DDMT multi-bookmark imports, including edges of bounded parts."""
import json

import numpy as np
import pandas as pd
import pytest

from validation_studio import recordings
from validation_studio.field_api import prepare
from validation_studio.field_batches import sections
from validation_studio.field_engine import run_field
from validation_studio.field_jobs import frames, selections
from validation_studio.field_stream import prepare_stream
from validation_studio.recording_parts import prepare_parts


HEADER = ("Category,Bookmark number,Acc_x,Acc_y,Acc_z,Mag_x,Mag_y,Mag_z,Date,Time hh:mm:ss,"
          "Acc_x sm,Acc_y sm,Acc_z sm,VeDBA,Mag X smoothed,Mag Y smoothed,Mag Z smoothed,VeDBA smoothed,")
SAMPLE = ("Category A,{bookmark},{x},-0.9104,-0.244385,-1.04541,0.956543,0.753662,16/03/2023,"
          "06:08:{second:02d},0.199219,-0.90625,-0.244141,0.00390625,-1.04883,0.960449,0.760742,0.00708008,")
ORIGIN = pd.Timestamp("2023-03-16 06:08:00")


def fixture(tmp_path, blocks):
    path = tmp_path / "bookmark_multi_master_0.csv"
    with path.open("w", newline="", encoding="utf-8") as out:
        out.write(HEADER + "\r\n")
        for second, count, mark in blocks:
            row = SAMPLE.format(second=second, bookmark=mark, x="0.198242" if mark == 1 else "2")
            out.write((row + "\r\n") * count)
    return path


def test_crowded_second_retained_with_original_positions_and_reference_only_category(tmp_path):
    path = fixture(tmp_path, [(t, 15 if t == 7 else 10, 1) for t in range(20)])
    data, audit = recordings.load_recording(path, source_offset=5_000_000)
    assert audit["source_rows"] == len(data) == 205
    assert audit["sessions"] == 1 and audit["ddmt_available"] and audit["sampling"] == "native"
    assert data.label.eq("Category A").all() and data.vedba_ddmt.eq(.00390625).all()
    assert data.timestamp.iloc[71] == ORIGIN + pd.Timedelta(7_066_666_667, "ns")
    assert data.timestamp.iloc[85] == ORIGIN + pd.Timedelta(seconds=8)
    clock = audit["clock_audit"]
    assert clock["dense_seconds"] == 1 and clock["overlap_seconds"] == 0
    assert clock["nominal_hz"] == 10 and clock["max_rows_per_second"] == 15
    assert clock["examples"] == [dict(timestamp="2023-03-16T06:08:07", first_row=5000071,
                                      last_row=5000085, rows=15, reason="High sample count")]
    assert any("5,000,071" in w for w in audit["warnings"])
    assert recordings.preview_mapping(path)["column_mapping"] == audit["column_mapping"]
    assert any(item["source"] == "Bookmark number" and item["target"] == "bookmark"
               for item in audit["column_mapping"])
    json.dumps(audit, allow_nan=False)
    # Category A is not a known model class. It cannot override or filter predictions.
    for name, table in [("marked", data), ("blank", data.assign(label=""))]:
        result = run_field(table, tmp_path / name, model_dir="motion-6", device="cpu")
        assert result["windows"] == 20
    files = [(tmp_path / name / "predictions.csv").read_bytes() for name in ("marked", "blank")]
    assert files[0] == files[1]


def test_bookmark_changes_preserve_normal_seconds_and_isolate_overlaps(tmp_path):
    source = fixture(tmp_path, [(0, 10, 1), (1, 4, 1), (1, 6, 2), (2, 10, 2),
                                (3, 10, 2), (3, 10, 3), (4, 10, 3)])
    data, audit = recordings.load_recording(source)
    assert len(data) == 60
    assert data.groupby("session", sort=False).size().tolist() == [40, 20]
    assert data.timestamp.iloc[14] == ORIGIN + pd.Timedelta(seconds=1.4)
    assert data.timestamp.iloc[30] == data.timestamp.iloc[40] == ORIGIN + pd.Timedelta(seconds=3)
    assert audit["clock_audit"]["overlap_seconds"] == 1
    assert audit["clock_audit"]["examples"][0]["first_row"] == 31
    # With an explicit rate each bookmark still has a valid 10 samples/s.
    explicit, _ = recordings.load_recording(source, rate_hz=10)
    pd.testing.assert_frame_equal(explicit, data)


@pytest.mark.parametrize("prepare_source", [prepare, prepare_stream])
def test_overlap_split_across_file_parts_reconstructs_both_second_clocks(tmp_path, monkeypatch, prepare_source):
    # An automatic part cut falls 5 samples into the second copy of second 5.
    source = fixture(tmp_path, [(t, 10, 1) for t in range(6)]
                     + [(5, 10, 2)] + [(t, 10, 2) for t in range(6, 12)])
    complete, _ = recordings.load_recording(source)
    monkeypatch.setattr(recordings, "MAX_ROWS", 65)
    folder = tmp_path / "sources"
    infos = prepare_parts(source, source.name, folder, None, False, 0, None, False, prepare_source)
    assert [item["source_rows"] for item in infos] == [65, 65]
    assert all(item["clock_audit"]["examples"][0]["first_row"] == 51 for item in infos)
    ticks = np.concatenate([np.load(folder / item["id"] / "clock.npy") for item in infos])
    np.testing.assert_array_equal(complete.timestamp.to_numpy(dtype="datetime64[ns]").astype("i8"), ticks)
    choice = selections(folder, [dict(source=r["id"], animal="", first=1) for r in infos], inference=True)
    streams = list(sections(frames(folder, choice, print, inference=True), print))
    assert len(streams) == 2
    result = pd.concat([s.data for s in streams], ignore_index=True)
    np.testing.assert_array_equal(complete.timestamp, result.timestamp)
    np.testing.assert_array_equal(complete.acc_x, result.acc_x)


def test_repeated_bookmark_intervals_not_combined(tmp_path):
    source = fixture(tmp_path, [(t, 10, mark) for mark in (1, 2) for t in range(4)])
    data, audit = recordings.load_recording(source)
    assert len(data) == 80 and audit["sessions"] == 2
    assert audit["clock_audit"]["overlap_seconds"] == 4
    assert audit["clock_audit"]["examples"][0]["first_row"] == 41
    # Filtering and the static mean must not mix the two overlapping streams.
    np.testing.assert_allclose(data.vedba, 0, atol=1e-10)


def test_unselected_bookmark_is_only_clock_context(tmp_path):
    source = fixture(tmp_path, [(0, 10, 1), (1, 10, 1), (1, 15, 2)])
    data, _ = recordings.load_recording(source, rate_hz=10, stop_row=20)
    assert len(data) == 20
    assert data.timestamp.iloc[-1] == ORIGIN + pd.Timedelta(seconds=1.9)
    with pytest.raises(ValueError, match="21–35"):
        recordings.load_recording(source, rate_hz=10)


def test_distinct_deployments_can_have_different_rates(tmp_path):
    path = fixture(tmp_path, [(t, 10, 1) for t in range(10)]
                   + [(0, 20, 1), (1, 4, 1), (1, 16, 2), (2, 20, 2)])
    lines = path.read_text().splitlines()
    path.write_text("Animal,Session," + lines[0] + "\n" + "".join(
        ("A,S1," if i < 100 else "B,S2,") + line + "\n" for i, line in enumerate(lines[1:])))
    data, audit = recordings.load_recording(path)
    assert audit["clock_audit"]["dense_seconds"] == audit["clock_audit"]["overlap_seconds"] == 0
    assert audit["sessions"] == 2 and audit["animals"] == ["A", "B"]
    assert data.groupby("animal_id", sort=False).size().tolist() == [100, 30]


def test_noisy_buckets_do_not_expand_report_without_bound(tmp_path):
    path = fixture(tmp_path, [(t, 13 if t % 3 == 0 else 10, 1) for t in range(60)])
    _, audit = recordings.load_recording(path)
    assert audit["clock_audit"]["dense_seconds"] == 20
    assert len(audit["clock_audit"]["examples"]) == 8


@pytest.mark.parametrize(("count", "rate", "reason"), [(21, 10, "Source Hz"), (1001, None, "1,000 Hz")])
def test_wrong_declared_rate_or_unsupported_count_names_original_problem(tmp_path, count, rate, reason):
    source = fixture(tmp_path, [(0, 10, 1), (1, count, 1), (2, 10, 1)])
    with pytest.raises(ValueError) as caught:
        recordings.load_recording(source, rate_hz=rate, source_offset=20_000_000)
    assert "2023-03-16 06:08:01" in str(caught.value)
    assert f"{count:,} measurements" in str(caught.value)
    assert f"20,000,011–{20_000_010 + count:,}" in str(caught.value)
    assert reason in str(caught.value)
