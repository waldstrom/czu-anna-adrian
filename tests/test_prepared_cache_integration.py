"""The Studio may reuse parsed data only when the source and its interpretation agree."""
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pandas as pd
import pytest

from validation_studio import engine
from validation_studio.runtime import digest, write_json
from test_workbench import source


@pytest.fixture
def registered(source, tmp_path):
    fixture, record = source
    path = tmp_path / "studio" / "datasets" / record["id"] / "input.csv"
    path.parent.mkdir(parents=True)
    shutil.copyfile(fixture, path)
    write_json(path.parent / "dataset.json", record)
    reference = tmp_path / "reference" / "input.csv"
    reference.parent.mkdir()
    shutil.copyfile(fixture, reference)
    return path, reference, engine._merge(engine.default_config(), record["profile"]["config"])


def record_parses(monkeypatch, path, *, include_header=False):
    actual = pd.read_csv
    reads = []

    def tracked(source, *args, **kwargs):
        if isinstance(source, (str, Path)) and Path(source) == path and (include_header or kwargs.get("nrows") != 0):
            reads.append(path)
        return actual(source, *args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", tracked)
    return reads


def assert_same_result(actual, expected):
    frame, audit = actual
    original, fresh_audit = expected
    assert audit == fresh_audit
    pd.testing.assert_frame_equal(frame, original, check_exact=True)


def test_restart_reuses_audit_and_rows_for_new_analysis(registered, monkeypatch):
    path, reference, config = registered
    # Populate via the plan's audit-only entry point in an independent process.
    script = ("import json, sys; from validation_studio.engine import audit_dataset; "
              "audit = audit_dataset(sys.argv[1], json.loads(sys.argv[2])); "
              "assert audit['ok'], audit")
    subprocess.run([sys.executable, "-c", script, str(path), json.dumps(config)],
                   cwd=Path(engine.__file__).resolve().parents[1], check=True)
    reads = record_parses(monkeypatch, path, include_header=True)

    updated = deepcopy(config)
    updated["features"]["include_pose"] = True
    updated["models"] = ["random_forest"]
    updated["tuning"].update(threads=1, trials=4)
    updated["label_pooling"] = "locomotion"
    updated["metadata"]["study_note"] = "current run"
    expected = engine._prepare(reference, updated)
    assert expected[1]["ok"]
    assert_same_result(engine._prepare(path, updated), expected)
    assert engine.audit_dataset(path, updated) == expected[1]
    assert reads == []


def test_same_size_edit_with_restored_mtime_invalidates_registered_source(registered, monkeypatch):
    path, reference, config = registered
    frame, audit = engine._prepare(path, config)
    original = path.read_bytes()
    timestamp = path.stat()
    reads = record_parses(monkeypatch, path)
    os.utime(path, ns=(timestamp.st_atime_ns, timestamp.st_mtime_ns + 1_000_000_000))
    assert_same_result(engine._prepare(path, config), (frame, audit))
    assert reads == []
    timestamp = path.stat()
    updated = original.replace(b"Walking", b"Stalked")
    assert updated != original and len(updated) == len(original)
    path.write_bytes(updated)
    os.utime(path, ns=(timestamp.st_atime_ns, timestamp.st_mtime_ns))
    reference.write_bytes(updated)
    observed = engine._prepare(path, config)
    assert observed[1]["ok"] and observed[1]["file_info"]["sha256"] == digest(path)
    assert observed[1]["file_info"]["sha256"] != audit["file_info"]["sha256"]
    assert not observed[0]["_label"].equals(frame["_label"])
    assert_same_result(observed, engine._prepare(reference, config))
    assert reads


def test_mapping_changes_rebuild_and_invalid_settings_retain_source_errors(registered, monkeypatch):
    path, reference, config = registered
    before, _ = engine._prepare(path, config)
    remapped = deepcopy(config)
    remapped["columns"].update(acc_x="Acc_y", acc_y="Acc_x")
    reads = record_parses(monkeypatch, path)
    result = engine._prepare(path, remapped)
    assert result[1]["ok"] and result[0]["acc_x"].equals(before["acc_y"])
    assert_same_result(result, engine._prepare(reference, remapped))
    assert reads
    reads.clear()
    assert engine.audit_dataset(path, remapped) == result[1]
    assert reads == []

    for section, changes in [("columns", {"acc_x": "missing_axis"}),
                             ("features", {"target_hz": 1000})]:
        broken = deepcopy(remapped)
        broken[section].update(changes)
        expected = engine.audit_dataset(reference, broken)
        assert not expected["ok"]
        assert engine.audit_dataset(path, broken) == expected


def test_decimal_policy_and_optional_sensor_checks_are_isolated(registered):
    path, reference, config = registered
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    raw["Acc_x"] = "1,25"
    raw["Mag_x"] = "broken"
    for target in (path, reference):
        raw.to_csv(target, index=False)

    accelerometer = deepcopy(config)
    accelerometer["metadata"]["decimal_separator"] = ","
    accelerometer["features"]["include_magnetometer"] = False
    frame, audit = engine._prepare(path, accelerometer)
    assert audit["ok"] and frame["acc_x"].eq(1.25).all()
    assert_same_result((frame, audit), engine._prepare(reference, accelerometer))
    for section, changes in [("metadata", {"decimal_separator": "."}),
                             ("features", {"include_magnetometer": True})]:
        updated = deepcopy(accelerometer)
        updated[section].update(changes)
        expected = engine.audit_dataset(reference, updated)
        assert any(issue["code"] == "invalid_sensor" for issue in expected["errors"])
        assert engine.audit_dataset(path, updated) == expected


def test_damaged_cache_is_rebuilt_and_can_be_reused(registered, monkeypatch):
    path, reference, config = registered
    expected = engine._prepare(reference, config)
    assert_same_result(engine._prepare(path, config), expected)
    cache_dir = path.parent / ".prepared-cache"
    # Damage the stored frame, leaving the registered CSV and dataset metadata intact.
    payload, = cache_dir.rglob("*.cache")
    payload.write_bytes(b"incomplete frame")
    reads = record_parses(monkeypatch, path)
    assert_same_result(engine._prepare(path, config), expected)
    assert reads
    reads.clear()
    assert_same_result(engine._prepare(path, config), expected)
    assert reads == []


def test_edit_during_parsing_cannot_publish_new_rows_under_old_source_digest(registered, monkeypatch):
    path, reference, config = registered
    original = path.read_bytes()
    changed = original.replace(b"Walking", b"Stalked")
    assert changed != original
    read = pd.read_csv
    switched = False

    def replace_before_first_row_read(source, *args, **kwargs):
        nonlocal switched
        if not switched and isinstance(source, (str, Path)) and Path(source) == path and kwargs.get("nrows") != 0:
            path.write_bytes(changed)
            switched = True
        return read(source, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(pd, "read_csv", replace_before_first_row_read)
        engine._prepare(path, config)
    assert switched
    path.write_bytes(original)
    assert_same_result(engine._prepare(path, config), engine._prepare(reference, config))


def test_block_definitions_and_sensor_ablation_reuse_full_frame(registered, monkeypatch):
    path, reference, config = registered
    original, audit = engine._prepare(path, config)
    assert audit["ok"] and "mag_x" in original
    reads = record_parses(monkeypatch, path)
    alternate = deepcopy(config)
    alternate["validation"].update(strategy="blocked_time", block_seconds=2, gap_seconds=0.5)
    alternate["features"]["include_magnetometer"] = False

    expected = engine._prepare(reference, alternate)
    assert expected[1]["ok"] and not expected[0]["_block"].equals(original["_block"])
    assert "mag_x" not in expected[0]
    assert engine.audit_dataset(path, alternate) == expected[1]
    assert_same_result(engine._prepare(path, alternate), expected)
    assert_same_result(engine._prepare(path, config), (original, audit))
    assert reads == []


@pytest.mark.parametrize("auto_first", [True, False])
def test_suggested_and_explicit_equivalent_mappings_share_cache(registered, monkeypatch, auto_first):
    path, reference, explicit = registered
    auto = deepcopy(explicit)
    auto["columns"].update(acc_x=None, acc_y="", label=None)
    first, second = (auto, explicit) if auto_first else (explicit, auto)
    expected = engine._prepare(reference, second)
    assert_same_result(engine._prepare(path, first), expected)
    reads = record_parses(monkeypatch, path, include_header=True)
    assert_same_result(engine._prepare(path, second), expected)
    assert reads == []
