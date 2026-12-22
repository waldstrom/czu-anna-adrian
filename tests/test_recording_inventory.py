"""Verify the recording inventory from the original files and published study."""
from pathlib import Path

import pytest

from scripts.build_recording_inventory import INVENTORY, ROOT, build, inspect_recording, read


def test_all_originals_match_study_and_archive():
    inventory = build()
    assert inventory == read(ROOT / INVENTORY)
    assert (inventory["sessions"], inventory["rows"], inventory["held_out_seconds"]) == (15, 3392375, 103135)
    assert list(inventory["animals"]) == [f"DT{i}" for i in range(1, 8)]
    archive = read(ROOT / "example_data/archive.json")
    for animal, group in inventory["animals"].items():
        files = group["recordings"]
        assert [r["start"] for r in files] == sorted(r["start"] for r in files)
        assert group["held_out_seconds"] == sum(r["held_out_seconds"] for r in files)
        for r in files:
            assert r["animal"] == animal and r["fold"] == group["fold"]
            assert r["id"] == Path(r["path"]).stem
            assert r["sha256"] == archive[Path(r["path"]).relative_to("example_data").as_posix()]
    # Logger IDs can be shared across different held-out animals.
    assert inventory["animals"]["DT1"]["recordings"][0]["logger"] == "032"
    assert {inventory["animals"][a]["recordings"][0]["logger"] for a in ("DT2", "DT5")} == {"168"}


def test_altered_original_fails_byte_check(tmp_path):
    sample = ROOT / "example_data/revision-dataset/032_DT1_3.txt"
    record = read(ROOT / INVENTORY)["animals"]["DT1"]["recordings"][-1]
    path = tmp_path / sample.name
    path.write_bytes(sample.read_bytes().replace(b"0.356201", b"0.356202", 1))
    with pytest.raises(ValueError, match="SHA-256"):
        inspect_recording(path, record["sha256"], {})


@pytest.mark.parametrize("field,change", [("rows", 1), ("rate_hz", 10), ("fold", 2), ("windows", 0)])
def test_inconsistent_paper_summary_is_rejected(field, change):
    sessions = read(ROOT / "models/paper_series.json")["sessions"]
    record = read(ROOT / INVENTORY)["animals"]["DT1"]["recordings"][-1]
    session = next(s for s in sessions if s["id"] == record["id"])
    with pytest.raises(ValueError, match="032_DT1_3.txt"):
        inspect_recording(ROOT / record["path"], record["sha256"], {**session, field: change})
