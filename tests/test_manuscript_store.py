"""Editorial decisions cannot cross evidence versions or overwrite newer work."""
from copy import deepcopy

import pytest

from validation_studio import manuscript_store as store


def packet():
    result = {"run_id": "a" * 32, "source_fingerprint": "b" * 64,
        "selection": {"primary_scenario_id": "single", "scenario_ids": ["single"]},
        "edits": [{"id": "E01", "after": "Verified run-specific wording.", "conflicts_with": ["AD01"]},
                  {"id": "AD01", "after": "Alternative replacement.", "conflicts_with": ["E01"]}],
        "run_paragraphs": [{"id": "RP01", "after": "Coherent methods and results."}]}
    for item in result["edits"] + result["run_paragraphs"]:
        item.update(title="Test paragraph", section="Methods", reason="Test evidence", before="Original wording.")
    return result


def test_decisions_are_persisted_and_bound_to_evidence_and_revision(tmp_path, monkeypatch):
    review = packet()
    monkeypatch.setattr(store, "_packet", lambda *_: deepcopy(review))
    initial = store.get_manuscript(tmp_path)
    assert initial["revision"] == 0
    assert set(initial["decisions"]) == {"E01", "AD01", "RP01"}
    choices = deepcopy(initial["decisions"])
    choices["E01"].update(status="accepted", text="My reviewed wording.", notes="Verify observer details before submission.")
    saved = store.save_manuscript(tmp_path, {"source_fingerprint": review["source_fingerprint"],
        "selection": review["selection"], "revision": 0, "decisions": choices})
    assert saved["revision"] == 1
    assert store.get_manuscript(tmp_path)["decisions"]["E01"] == choices["E01"]
    assert saved["history"][0]["counts"]["accepted"] == 1
    assert (tmp_path / "artifacts/manuscript/decisions" / ("b" * 64 + ".json")).is_file()
    assert "My reviewed wording." in (tmp_path / "artifacts/manuscript/review.html").read_text()
    assert "My reviewed wording." in (tmp_path / "artifacts/manuscript/draft.md").read_text()
    with pytest.raises(store.ReviewConflict, match="another view"):
        store.save_manuscript(tmp_path, {"source_fingerprint": "b" * 64, "revision": 0, "decisions": choices})
    review["source_fingerprint"] = "c" * 64
    with pytest.raises(store.ReviewConflict, match="evidence"):
        store.save_manuscript(tmp_path, {"source_fingerprint": "b" * 64, "revision": 1, "decisions": choices})
    current = store.get_manuscript(tmp_path)
    assert current["revision"] == 0
    assert all(x["status"] == "pending" for x in current["decisions"].values())
    assert store.historical_decisions(tmp_path, "b" * 64)["decisions"]["E01"]["text"] == "My reviewed wording."


def test_overlapping_replacements_and_unknown_ids_are_not_silently_exported(tmp_path, monkeypatch):
    review = packet()
    monkeypatch.setattr(store, "_packet", lambda *_: deepcopy(review))
    choices = store.get_manuscript(tmp_path)["decisions"]
    choices["E01"]["status"] = choices["AD01"]["status"] = "accepted"
    payload = {"source_fingerprint": "b" * 64, "revision": 0, "decisions": choices}
    with pytest.raises(store.ReviewConflict, match="overlapping"):
        store.save_manuscript(tmp_path, payload)
    choices["AD01"]["status"] = "pending"
    choices["FOREIGN_RUN_EDIT"] = {"status": "accepted", "text": "Unrelated", "notes": ""}
    with pytest.raises(ValueError, match="Unknown manuscript"):
        store.save_manuscript(tmp_path, payload)
    with pytest.raises(ValueError, match="fingerprint"):
        store.historical_decisions(tmp_path, "../../request")
