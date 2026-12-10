"""Publication refresh must keep frozen analysis and mutable author facts apart."""
from pathlib import Path

import pytest

from validation_studio.runtime import digest
from validation_studio.worker import verify_analysis_inputs


def record(path, root):
    return {"filename": path.relative_to(root).as_posix(), "sha256": digest(path)}


def test_changed_prediction_rejected_but_metadata_can_be_updated(tmp_path):
    prediction = tmp_path / "predictions_oof.csv"
    prediction.write_text("animal_id,label,prediction\n001,resting,resting\n")
    author = tmp_path / "author_metadata" / "animal_metadata.csv"
    author.parent.mkdir()
    author.write_text("animal_id,site_id\n001,unknown\n")
    result = {"artifacts": [record(prediction, tmp_path), record(author, tmp_path)]}
    author.write_text("animal_id,site_id\n001,confirmed\n")
    assert verify_analysis_inputs(result, tmp_path)["checked_files"] == 1
    prediction.write_text("animal_id,label,prediction\n001,resting,running\n")
    with pytest.raises(ValueError, match="predictions_oof.csv"):
        verify_analysis_inputs(result, tmp_path)


def test_campaign_scenario_and_comparison_sources_both_verified(tmp_path):
    scenario = tmp_path / "scenarios" / "baseline"
    scenario.mkdir(parents=True)
    prediction = scenario / "predictions_oof.csv"
    prediction.write_text("animal_id,label\nNA,resting\n")
    comparison = tmp_path / "paired_effects.csv"
    comparison.write_text("metric,estimate\naccuracy,0.1\n")
    result = {"artifacts": [record(comparison, tmp_path)], "scenarios": [
        {"artifacts_path": "scenarios/baseline", "result": {"artifacts": [record(prediction, scenario)]}}]}
    assert verify_analysis_inputs(result, tmp_path)["checked_files"] == 2
    prediction.unlink()
    with pytest.raises(ValueError, match="scenarios/baseline/predictions_oof.csv"):
        verify_analysis_inputs(result, tmp_path)
