"""Revised TXT ingestion must preserve timing/context and source identity."""
from pathlib import Path
import csv
import errno
import json
import zipfile

import pandas as pd
import pytest
from openpyxl import Workbook

from validation_studio import revision_data as rd
from validation_studio.runtime import digest


HEADER = ["Filename", *rd.RAW_AXES, "Date", "Time hh:mm:ss.ddd", "Acc_x sm", "Marked event", ""]


def workbook(path):
    book = Workbook()
    sheet = book.active
    sheet.append(["Filename is Animal_ID"])
    for code, name in enumerate(rd.BEHAVIORS, 1):
        sheet.append([None, f"{name},{code}.000000"])
    book.save(path)
    return path


def source(path, codes=("0.000000", "5.000000", "7.000000", "8.000000"),
           times=None, filename=None, x=None):
    filename = filename or "_".join(path.stem.split("_")[:2])
    times = times or [f"19:10:15.{i * 100:03d}" for i in range(len(codes))]
    x = x or ["0.1"] * len(codes)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(HEADER)
        for index, (code, stamp) in enumerate(zip(codes, times)):
            writer.writerow([filename, x[index], ".2", ".3", ".4", ".5", ".6", "13/08/2024", stamp, "999", code, ""])
    return path


@pytest.fixture
def inputs(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    explanation = workbook(tmp_path / "explanation_revision_data.xlsx")
    return raw, explanation, tmp_path / "dataset" / "input.csv"


def test_author_workbook_mapping_is_exact():
    path = Path(__file__).resolve().parents[1] / "example_data/explanation_revision_data.xlsx"
    mapping = rd.load_event_mapping(path)
    assert mapping["codes"] == {0: "0", 1: "Vigilance", 2: "Walking", 3: "Running", 4: "Foraging",
                                 5: "Resting", 6: "Trotting", 7: "Other", 8: "Sleeping"}
    assert mapping["other_codes"] == [7]
    assert mapping["workbook_sha256"] == digest(path)


def test_float_codes_other_context_and_measured_timestamps_survive_import(inputs):
    raw, explanation, output = inputs
    path = source(raw / "032_DT1_3.txt", times=["19:10:15.181", "19:10:15.272", "19:10:15.363", "19:10:15.454"])
    original = path.read_bytes()
    updates = []
    imported = rd.import_revision_dataset(raw, output, explanation, chunksize=2, progress=updates.append)
    frame = pd.read_csv(output, keep_default_na=False)
    assert frame.Category.tolist() == ["0", "Resting", "0", "Sleeping"]
    assert frame.Marked_event_code.tolist() == [0, 5, 0, 8]
    assert frame.Original_event_code.tolist() == [0, 5, 7, 8]
    assert frame.Timestamp.tolist() == ["2024-08-13T19:10:15.181", "2024-08-13T19:10:15.272",
                                       "2024-08-13T19:10:15.363", "2024-08-13T19:10:15.454"]
    assert set(frame.Animal_ID) == {"DT1"}
    assert set(frame.Source_Animal_ID) == {"032_DT1"}
    assert set(frame.Recording_ID) == {"032_DT1_3"}
    assert frame.Source_line.tolist() == [2, 3, 4, 5]
    assert "Acc_x sm" not in frame.columns
    assert frame.Acc_x.tolist() == [.1] * 4
    assert imported["audit"]["rows"] == 4
    assert imported["audit"]["unlabelled_rows"] == 2
    assert imported["profile"]["config"]["timestamp_policy"] == "exact_elapsed"
    assert imported["profile"]["config"]["unlabelled_policy"] == "context_only"
    assert imported["audit"]["timing"]["observed_interval_ms_median"] == 91
    assert imported["audit"]["timing"]["physical_sampling_rate_verified"] is False
    assert path.read_bytes() == original
    assert imported["provenance"]["files"][0]["sha256"] == digest(path)
    assert updates[-1]["completed"] == updates[-1]["total"] == 1
    assert imported["profile"]["readiness"]["can_run"] is False  # seven animals are required for the preset


def test_multiple_files_group_by_biological_animal_but_do_not_join_context(inputs):
    raw, explanation, output = inputs
    source(raw / "032_DT1.txt", codes=["1", "2"])
    source(raw / "032_DT1_2.txt", codes=["1", "2"], times=["19:10:15.200", "19:10:15.300"])
    imported = rd.import_revision_dataset(raw, output, explanation, chunksize=1)
    frame = pd.read_csv(output)
    assert frame.Animal_ID.nunique() == 1
    assert set(frame.Recording_ID) == {"032_DT1", "032_DT1_2"}
    assert len(frame) == 4 and imported["audit"]["rows"] == 4


def test_repeated_and_backwards_times_are_retained_and_audited_across_chunks_and_files(inputs):
    raw, explanation, output = inputs
    source(raw / "032_DT1.txt", codes=["1", "2", "2", "3"],
           times=["19:10:15.100", "19:10:15.200", "19:10:15.200", "19:10:15.100"])
    source(raw / "032_DT1_2.txt", codes=["4", "5"], times=["19:10:15.200", "19:10:15.300"])
    imported = rd.import_revision_dataset(raw, output, explanation, chunksize=2)
    frame = pd.read_csv(output)
    assert len(frame) == 6
    assert frame.Recording_ID.tolist() == ["032_DT1", "032_DT1", "032_DT1|clock:2", "032_DT1|clock:3", "032_DT1_2", "032_DT1_2"]
    overlap = pd.read_csv(imported["sidecars"]["overlaps"])
    assert overlap.source_line.tolist() == [4, 5, 2]
    assert overlap.first_source_line.tolist() == [3, 2, 3]
    assert imported["audit"]["overlaps"]["repeated_animal_timestamp_rows"] == 3
    assert imported["audit"]["overlaps"]["original_label_disagreement_rows"] == 2
    assert imported["audit"]["timing"]["non_increasing_clock_boundaries"] == 2
    assert imported["audit"]["file_interval_overlaps"]


@pytest.mark.parametrize("bad", ["5.1", "NaN", "inf", "9.000000", "", "0.000000000000001"])
def test_invalid_or_unknown_float_codes_refuse_import_without_partial_artifacts(inputs, bad):
    raw, explanation, output = inputs
    source(raw / "168_DT2.txt", codes=["1.000000", bad])
    with pytest.raises(ValueError, match="Marked event"):
        rd.import_revision_dataset(raw, output, explanation, chunksize=1)
    assert not output.exists()
    assert list(output.parent.iterdir()) == []


@pytest.mark.parametrize("bad_kind", ["identity", "timestamp", "sensor"])
def test_invalid_source_identity_clock_or_axis_is_rejected(inputs, bad_kind):
    raw, explanation, output = inputs
    kwargs = {"filename": "168_DT3"} if bad_kind == "identity" else {"times": ["25:00:00.000"] * 4} if bad_kind == "timestamp" else {"x": ["nan"] * 4}
    source(raw / "168_DT2.txt", **kwargs)
    with pytest.raises(ValueError):
        rd.import_revision_dataset(raw, output, explanation)
    assert not output.exists()


def test_all_seven_animals_are_ready_and_discovery_prefers_revision_directory(tmp_path):
    folder = tmp_path / "example_data" / "revision-dataset"
    folder.mkdir(parents=True)
    workbook(tmp_path / "example_data" / "explanation_revision_data.xlsx")
    for animal in range(1, 8):
        source(folder / f"032_DT{animal}.txt", codes=["1", "2", "0", "7"])
    found = rd.discover_revision_inputs(tmp_path)
    assert found["available"] and found["file_count"] == 7
    imported = rd.import_revision_dataset(found["paths"], tmp_path / "out/input.csv", found["workbook_path"])
    assert imported["profile"]["readiness"]["can_run"]
    assert imported["audit"]["animals"] == list(rd.ANIMALS)
    assert imported["audit"]["labelled_rows"] == 14 and imported["audit"]["unlabelled_rows"] == 14


def test_secure_zip_import_and_duplicate_case_or_traversal_rejection(inputs, tmp_path):
    raw, explanation, output = inputs
    txt = source(raw / "032_DT1.txt")
    archive = tmp_path / "inputs.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.write(txt, "revision-dataset/032_DT1.txt")
        zipped.write(explanation, "explanation_revision_data.xlsx")
    imported = rd.import_revision_dataset(archive, output)
    assert imported["provenance"]["archive"]["sha256"] == digest(archive)
    assert len(pd.read_csv(output)) == 4
    for index, dangerous in enumerate(("../032_DT1.txt", "revision-dataset/032_dt1.TXT")):
        unsafe = tmp_path / f"unsafe{index}.zip"
        with zipfile.ZipFile(unsafe, "w") as zipped:
            zipped.write(txt, "032_DT1.txt")
            zipped.write(txt, dangerous)
        with pytest.raises(ValueError):
            rd.import_revision_dataset(unsafe, tmp_path / f"bad{index}/input.csv", explanation)


def test_existing_output_is_never_overwritten(inputs):
    raw, explanation, output = inputs
    source(raw / "032_DT1.txt")
    output.parent.mkdir()
    output.write_text("preserve existing data")
    with pytest.raises(FileExistsError):
        rd.import_revision_dataset(raw, output, explanation)
    assert output.read_text() == "preserve existing data"


def test_nanosecond_clock_precision_is_preserved(inputs):
    raw, explanation, output = inputs
    source(raw / "032_DT1.txt", codes=["1", "2"], times=["19:10:15.181123456", "19:10:15.272987654"])
    rd.import_revision_dataset(raw, output, explanation)
    assert pd.read_csv(output).Timestamp.tolist() == ["2024-08-13T19:10:15.181123456", "2024-08-13T19:10:15.272987654"]


def test_uploaded_file_list_can_include_its_workbook(inputs):
    raw, explanation, output = inputs
    txt = source(raw / "032_DT1.txt")
    imported = rd.import_revision_dataset([txt, explanation], output)
    assert imported["provenance"]["workbook"] == explanation.name
    assert imported["audit"]["rows"] == 4


def test_mapping_conflict_blocks_import(inputs):
    raw, explanation, output = inputs
    source(raw / "032_DT1.txt")
    book = Workbook()
    for code, name in enumerate(rd.BEHAVIORS, 1):
        book.active.append([f"{name},{code}"])
    book.active.append(["Running,5.000000"])
    book.save(explanation)
    with pytest.raises(ValueError, match="more than one behavior"):
        rd.import_revision_dataset(raw, output, explanation)


def test_parallel_parse_preserves_file_order_clock_boundaries_and_first_observations(inputs, tmp_path, monkeypatch):
    raw, explanation, output = inputs
    source(raw / "032_DT1.txt", codes=["1", "2", "3"], times=["19:10:15.100", "19:10:15.200", "19:10:15.200"])
    source(raw / "168_DT2.txt")
    source(raw / "182_DT1.txt", codes=["4", "5"], times=["19:10:15.200", "19:10:15.100"], x=["0.1", "0.9"])
    monkeypatch.setattr(rd, "_import_workers", lambda *_: 1)
    serial = rd.import_revision_dataset(raw, output, explanation, chunksize=2)
    monkeypatch.setattr(rd, "_import_workers", lambda *_: 3)
    updates = []
    other = tmp_path / "parallel" / output.name
    parallel = rd.import_revision_dataset(raw, other, explanation, chunksize=2, progress=updates.append)
    assert parallel["audit"] == serial["audit"] and other.read_bytes() == output.read_bytes()
    for key in serial["sidecars"]:
        assert Path(parallel["sidecars"][key]).read_bytes() == Path(serial["sidecars"][key]).read_bytes()
    overlaps = pd.read_csv(parallel["sidecars"]["overlaps"])
    assert overlaps.source_file.tolist() == ["032_DT1.txt", "182_DT1.txt", "182_DT1.txt"]
    assert overlaps.first_source_line.tolist() == [3, 3, 2]
    assert overlaps.same_raw_axes_as_first.tolist() == [1, 1, 0]
    assert all(a["rows"] <= b["rows"] for a, b in zip(updates, updates[1:]))
    assert updates[-1]["completed"] == updates[-1]["total"] == 3


def test_failed_parallel_callback_leaves_no_partial_import(inputs, monkeypatch):
    raw, explanation, output = inputs
    source(raw / "032_DT1.txt")
    source(raw / "168_DT2.txt")
    monkeypatch.setattr(rd, "_import_workers", lambda *_: 2)
    def cancelled(_):
        raise RuntimeError("Stop import")
    with pytest.raises(RuntimeError, match="Stop import"):
        rd.import_revision_dataset(raw, output, explanation, chunksize=2, progress=cancelled)
    assert list(output.parent.iterdir()) == []


def test_parallel_progress_works_when_windows_denies_progress_file_access(inputs, monkeypatch):
    raw, explanation, output = inputs
    paths = [source(raw / "032_DT1.txt"), source(raw / "168_DT2.txt"),
             source(raw / "172_DT3.txt", codes=["1", "2"])]
    monkeypatch.setattr(rd, "_import_workers", lambda *_: 2)
    original_open = Path.open

    def open_with_progress_lock(path, *args, **kwargs):
        if path.name.endswith(".progress.json"):
            raise PermissionError(errno.EACCES, "Permission denied", str(path))
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_with_progress_lock)
    updates = []

    def observe(update):
        # This also checks the worker side when a small file finishes before polling.
        assert not list(output.parent.glob(".revision-import-*/*.progress.json"))
        updates.append(update)

    imported = rd.import_revision_dataset(raw, output, explanation, chunksize=1, progress=observe)
    assert imported["audit"]["rows"] == 10
    assert [file["sha256"] for file in imported["provenance"]["files"]] == [digest(path) for path in paths]
    completed_files = [u for u in updates if u.get("event") == "file_complete"]
    assert {u["workers"] for u in completed_files} == {2}
    assert {u["file_index"] for u in completed_files} == {1, 2, 3}
    assert {u["source_file"]: u["file_rows"] for u in completed_files} == {
        info["filename"]: info["rows"] for info in imported["provenance"]["files"]}
    assert all(a["rows"] <= b["rows"] for a, b in zip(updates, updates[1:]))
    assert updates[-1]["completed"] == 3 and updates[-1]["rows"] == 10
    assert updates[0]["stage"] == "import_setup" and updates[0]["workers"] == 2
    assert [u["stage"] for u in updates[-3:]] == ["assembling_csv", "import_checksum", "import_complete"]
    assert imported["audit"]["source"]["sha256"] in updates[-1]["message"]


def test_parallel_import_reports_worker_data_error_and_discards_partial_output(inputs, monkeypatch):
    raw, explanation, output = inputs
    source(raw / "032_DT1.txt")
    source(raw / "168_DT2.txt", codes=["1", "99"])
    monkeypatch.setattr(rd, "_import_workers", lambda *_: 2)

    with pytest.raises(ValueError, match=r"Unknown Marked event codes in 168_DT2\.txt"):
        rd.import_revision_dataset(raw, output, explanation, chunksize=1, progress=lambda _: None)
    assert list(output.parent.iterdir()) == []
