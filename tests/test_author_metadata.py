"""Author-record checks protect denominators and identity in generated tables."""
from validation_studio.author_metadata import parse_metadata, freeze_metadata


def test_preserves_identifiers_and_unknowns():
    value = parse_metadata("animal_id,site_id,raw_acceleration_hz\n001,site-A,10\nNA,site-B,\n")
    assert value["validation"]["ok"]
    assert [row["animal_id"] for row in value["animals"]] == ["001", "NA"]
    assert value["animals"][1]["raw_acceleration_hz"] is None


def test_missing_records_are_pending_not_zero():
    value = parse_metadata()
    assert value["validation"]["ok"]
    assert value["animals"] == value["annotations"] == []
    assert len(value["validation"]["warnings"]) == 2


def test_annotation_units_and_record_types():
    value = parse_metadata(annotation_csv="record_type,animal_id,video_id,video_duration_hours,video_duration_unit,annotated_hours\nrecording,001,v1,2,camera-hours,0.5\nbehavior_summary,001,v1,,,0.2\n")
    assert value["validation"]["ok"]
    assert value["annotations"][0]["record_type"] == "recording_summary"
    assert value["annotations"][0]["video_duration_unit"] == "camera_hours"
    assert value["annotations"][1]["video_duration_hours"] is None


def test_invalid_values_and_missing_headers_are_rejected():
    assert not parse_metadata("not_an_id\nA\n")["validation"]["ok"]
    assert not parse_metadata("animal_id,raw_acceleration_hz\nA,nan\n")["validation"]["ok"]
    assert not parse_metadata(annotation_csv="record_type,bout_count\nbehavior,2.5\n")["validation"]["ok"]
    assert not parse_metadata(annotation_csv="record_type,annotated_hours\nrecording,-2\n")["validation"]["ok"]


def test_unknown_duration_denominator_warns():
    value = parse_metadata(annotation_csv="record_type,video_id,video_duration_hours\nrecording,v1,185\n")
    assert value["validation"]["ok"]
    assert any("denominator" in item["message"] for item in value["validation"]["warnings"])


def test_agreement_can_have_negative_kappa():
    value = parse_metadata(annotation_csv="record_type,agreement_metric,agreement_value\nagreement,Cohen kappa,-0.1\n")
    assert value["validation"]["ok"]
    assert value["annotations"][0]["agreement_value"] == -.1


def test_freeze_keeps_exact_source_and_hash(tmp_path):
    text = "animal_id,site_id\n001,A\n"
    metadata = parse_metadata(text, study={"study_name": "Synthetic validation fixture"})
    output = freeze_metadata(metadata, tmp_path)
    assert (tmp_path / "author_metadata" / "animal_metadata.csv").read_text() == text
    assert output["source_files"][0]["sha256"]
    assert "animal_csv" not in output
    assert output["study"]["study_name"] == "Synthetic validation fixture"
