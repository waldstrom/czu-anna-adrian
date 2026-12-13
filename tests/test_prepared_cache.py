"""Disk cache fidelity, integrity and publication on concurrent starts."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from validation_studio import prepared_cache


KEY = sha256(b"import settings").hexdigest()


def sample(marker=0):
    frame = pd.DataFrame({
        "_row_id": np.array([7, 1, 2, 10], dtype=np.int64),
        "_timestamp": pd.to_datetime([1, 1_000_000_001, 1_000_000_099, 9_000_000_002], utc=True),
        "_label": ["NA", "001", "日本", ""],
        "acc_x": [-0., np.nan, np.finfo(float).tiny, 1. + marker],
        "acc_y": np.array([4, 0, 17, 251], dtype=np.uint8),
    }, index=pd.RangeIndex(19, 23, name="sample"))
    return frame, {"ok": True, "summary": {"row_count": len(frame)}, "original_label": "羽", "marker": marker}


def test_lossless_frame_and_verified_audit_only(tmp_path, monkeypatch):
    pq = pytest.importorskip("pyarrow.parquet")
    frame, audit = sample()
    assert prepared_cache.save_prepared(tmp_path, KEY, frame, audit)
    loaded, cached_audit = prepared_cache.load_prepared(tmp_path, KEY)
    pd.testing.assert_frame_equal(frame, loaded, check_exact=True, check_index_type=True)
    assert np.signbit(loaded.acc_x.iloc[0]) and cached_audit == audit
    monkeypatch.setattr(pq.ParquetFile, "read", lambda *args, **kwargs: pytest.fail("decoded frame"))
    assert prepared_cache.load_prepared(tmp_path, KEY, audit_only=True) == (None, audit)


def test_damaged_or_misidentified_files_miss_even_for_audits(tmp_path):
    pytest.importorskip("pyarrow")
    frame, audit = sample()
    assert prepared_cache.save_prepared(tmp_path, KEY, frame, audit)
    (stored,) = tmp_path.rglob("*.cache")
    other_key = sha256(b"other settings").hexdigest()
    stored.with_name(other_key + ".cache").write_bytes(stored.read_bytes())
    assert prepared_cache.load_prepared(tmp_path, other_key, audit_only=True) is None
    with stored.open("r+b") as handle:
        handle.seek(30)
        value = handle.read(1)[0] ^ 1
        handle.seek(30)
        handle.write(bytes([value]))
    assert prepared_cache.load_prepared(tmp_path, KEY) is None
    assert prepared_cache.load_prepared(tmp_path, KEY, audit_only=True) is None
    assert prepared_cache.save_prepared(tmp_path, KEY, frame, audit)
    assert prepared_cache.load_prepared(tmp_path, KEY, audit_only=True) == (None, audit)


def test_failed_write_leaves_old_generation_readable(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    frame, audit = sample()
    assert prepared_cache.save_prepared(tmp_path, KEY, frame, audit)

    def unavailable(*args):
        raise PermissionError("Simulated blocked publication")

    monkeypatch.setattr(prepared_cache, "_replace_with_retry", unavailable)
    assert not prepared_cache.save_prepared(tmp_path, KEY, *sample(2))
    assert prepared_cache.load_prepared(tmp_path, KEY, audit_only=True) == (None, audit)
    assert not list(tmp_path.rglob(".pending-*"))
    assert not prepared_cache.save_prepared(tmp_path, KEY, frame, {**audit, "ok": False})


def test_readers_only_observe_complete_generations(tmp_path):
    pytest.importorskip("pyarrow")
    assert prepared_cache.save_prepared(tmp_path, KEY, *sample(0))

    def write_and_check(marker):
        assert prepared_cache.save_prepared(tmp_path, KEY, *sample(marker))
        found, audit = prepared_cache.load_prepared(tmp_path, KEY)
        expected, expected_audit = sample(audit["marker"])
        pd.testing.assert_frame_equal(found, expected, check_exact=True)
        assert audit == expected_audit

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(write_and_check, range(1, 10)))


def test_csv_header_checksum_source_and_parser_version(tmp_path, monkeypatch):
    import json
    from unittest.mock import Mock

    info = {"name": "input.csv", "sha256": KEY, "size_bytes": 78, "delimiter": ";", "encoding": "cp1252"}
    columns = ["Höhe", "ID", "A|B"]
    load = Mock(return_value=(info, columns))
    assert prepared_cache.get_cached_csv_header(tmp_path, KEY, load) == (info, columns)
    assert prepared_cache.get_cached_csv_header(tmp_path, KEY, load) == (info, columns)
    assert load.call_count == 1
    record = tmp_path / "csv-header.json"
    saved = json.loads(record.read_text(encoding="utf-8"))
    saved["payload"]["columns"].reverse()
    record.write_text(json.dumps(saved), encoding="utf-8")
    assert prepared_cache.get_cached_csv_header(tmp_path, KEY, load) == (info, columns)
    assert load.call_count == 2

    other = sha256(b"different bytes").hexdigest()
    changed = ({**info, "sha256": other}, ["ID", "Zeit"])
    load.return_value = changed
    assert prepared_cache.get_cached_csv_header(tmp_path, other, load) == changed
    assert load.call_count == 3
    monkeypatch.setattr(prepared_cache, "_HEADER_FORMAT", prepared_cache._HEADER_FORMAT + 1)
    assert prepared_cache.get_cached_csv_header(tmp_path, other, load) == changed
    assert load.call_count == 4


def test_unstable_csv_header_is_not_published_and_source_errors_propagate(tmp_path):
    info = {"name": "input.csv", "sha256": KEY, "size_bytes": 78, "delimiter": ",", "encoding": "utf-8-sig"}
    loaded = prepared_cache.get_cached_csv_header(tmp_path, KEY, lambda: (info, ["a"]), is_current=lambda: False)
    assert loaded == (info, ["a"])
    assert not (tmp_path / "csv-header.json").exists()

    def broken():
        raise ValueError("CSV cannot be parsed")

    with pytest.raises(ValueError, match="CSV cannot be parsed"):
        prepared_cache.get_cached_csv_header(tmp_path, KEY, broken)
