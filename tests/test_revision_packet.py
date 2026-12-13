"""Revision packets must remain honest when an overnight campaign is partial."""
from copy import deepcopy
import csv
import errno
import json
from pathlib import Path

import pytest

from validation_studio import runtime
from validation_studio.revision_packet import DEMO, generate_revision_packet


def read_rows(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def stage(stage_id="primary", *, windows=100, accuracy=.8):
    config = {"sampling_hz": 10, "expected_animals": 2, "input_stage": "preprocessed",
              "timestamp_policy": "uniform_within_second", "animal_id_policy": "logger_individual_suffix",
              "other_policy": "exclude", "models": ["xgboost", "random_forest"],
              "features": {"window_seconds": 1, "stride_seconds": 1, "smoothing_samples": 5,
                           "smoothing_polyorder": 2, "static_window_seconds": 2, "transition_policy": "drop"},
              "validation": {"strategy": "leave_one_animal_out", "inner_splits": 3},
              "tuning": {"trials": 20, "metric": "macro_f1"}}
    model = {"pooled": {"n_windows": windows, "accuracy": accuracy, "macro_f1": .6, "mcc": .5,
                         "kappa": .4, "auc_ovr_macro": .9,
                         "per_class": [{"label": "foraging", "support": windows, "precision": accuracy,
                                        "recall": accuracy, "f1": accuracy, "animals": 2},
                                       {"label": "sleeping", "support": 0, "precision": None,
                                        "recall": None, "f1": None, "auc_ovr": None, "animals": 0}]},
             "per_animal": [{"animal_id": "001", "n_windows": 90, "accuracy": .9, "macro_f1": .7},
                            {"animal_id": "NA", "n_windows": 10, "accuracy": .3, "macro_f1": .5}],
             "bootstrap": {"intervals": {"accuracy": {"lower": .3, "upper": .9, "level": .95}}}}
    return {"id": stage_id, "label": stage_id, "priority": 1, "required": True, "status": "completed",
            "artifacts_path": f"stages/{stage_id}", "config": config,
            "result": {"status": "completed", "summary": {"outer_folds": 2, "animal_count": 2},
                       "folds": [{"fold": 1}, {"fold": 2}],
                       "partition_isolation": {"new_processing_checks_passed": True,
                                               "upstream_preprocessing_verified": False},
                       "models": {"xgboost": model, "random_forest": deepcopy(model)},
                       "paired_comparisons": [{"model_a": "xgboost", "model_b": "random_forest",
                           "direction": "model_a minus model_b", "pooled_difference": {"accuracy": -.02},
                           "per_animal": [{"animal_id": "001", "accuracy": -.1}, {"animal_id": "NA", "accuracy": .02}],
                           "conditional_bootstrap_intervals": {"accuracy": {"lower": -.1, "upper": .02}}}]}}


def campaign(stages, **kwargs):
    return {"kind": "overnight", "status": "running", "stages": stages, **kwargs}


def test_partial_campaign_exports_only_verified_results_and_retains_failures(tmp_path):
    primary = stage()
    failed = stage("no-magnetometer", accuracy=.9999)
    failed.update(status="failed", error="worker interrupted")
    running = stage("no-vedba", accuracy=.9998)
    running["status"] = "running"
    result = generate_revision_packet(campaign([primary, failed, running]), tmp_path)
    assert result["primary_verified"] is True
    assert result["pending_required_stages"] == ["no-magnetometer", "no-vedba"]
    assert read_rows(tmp_path / "revision/sensitivity_metrics.csv") == []
    text = (tmp_path / result["manuscript"]).read_text()
    assert "0.9999" not in text and "0.9998" not in text
    states = read_rows(tmp_path / "revision/stage_status.csv")
    assert states[1]["status"] == "failed" and states[1]["error"] == "worker interrupted"
    assert "Required work pending" in text


@pytest.mark.parametrize("problem", ["missing_fold", "duplicate_fold", "isolation_failed", "missing_model", "wrong_expected_animals"])
def test_completed_label_cannot_hide_incomplete_evidence(tmp_path, problem):
    primary = stage()
    if problem == "missing_fold":
        primary["result"]["folds"].pop()
    elif problem == "duplicate_fold":
        primary["result"]["folds"][1]["fold"] = 1
    elif problem == "isolation_failed":
        primary["result"]["partition_isolation"]["new_processing_checks_passed"] = False
    elif problem == "missing_model":
        primary["result"]["models"].pop("random_forest")
    else:
        primary["config"]["expected_animals"] = 7
    result = generate_revision_packet(campaign([primary]), tmp_path)
    assert result["primary_verified"] is False
    assert read_rows(tmp_path / "revision/primary_metrics.csv") == []
    assert "Primary numerical Results text is pending" in (tmp_path / result["manuscript"]).read_text()


def test_equal_animal_summary_preserves_denominators_undefined_values_and_ids(tmp_path):
    primary = stage()
    manifest = generate_revision_packet(campaign([primary]), tmp_path)
    rows = read_rows(tmp_path / "revision/primary_metrics.csv")
    pooled = next(row for row in rows if row["model"] == "xgboost" and row["averaging"] == "pooled_out_of_fold")
    equal = next(row for row in rows if row["model"] == "xgboost" and row["averaging"] == "equal_weight_animals")
    assert float(pooled["accuracy"]) == .8
    assert float(equal["accuracy"]) == pytest.approx(.6)
    assert equal["accuracy_eligible_animals"] == "2"
    assert equal["mcc"] == "" and equal["mcc_eligible_animals"] == "0"
    animals = read_rows(tmp_path / "revision/primary_per_animal.csv")
    assert {row["animal_id"] for row in animals} == {"001", "NA"}
    classes = read_rows(tmp_path / "revision/primary_per_class.csv")
    assert all(row["f1"] == "" for row in classes if row["label"] == "sleeping")
    paired = read_rows(tmp_path / "revision/paired_classifier_differences.csv")
    assert any(row["averaging"] == "paired_pooled" and float(row["difference"]) == -.02 for row in paired)
    assert "no repeated-fold significance test" in (tmp_path / manifest["manuscript"]).read_text()


def test_sensitivities_never_select_a_winner_or_invent_pairing(tmp_path):
    primary, optional = stage(), stage("window-2s", windows=42, accuracy=.99)
    optional.update(required=False, priority=6)
    manifest = generate_revision_packet(campaign([primary, optional]), tmp_path)
    rows = read_rows(tmp_path / "revision/sensitivity_metrics.csv")
    assert {row["total_test_windows"] for row in rows} == {"42"}
    assert all("not a paired effect" in row["comparison_scope"] for row in rows)
    manuscript = (tmp_path / manifest["manuscript"]).read_text()
    assert "Pooled accuracy was 0.800" in manuscript
    assert "Pooled accuracy was 0.990" not in manuscript
    assert "no scenario is selected by its test score" in manuscript


def test_audit_counts_are_actual_reconstructed_coverage_not_historical_hours(tmp_path):
    primary = stage()
    source = tmp_path / "stages/primary"
    source.mkdir(parents=True)
    (source / "audit.json").write_text(json.dumps({"summary": {"row_count": 41, "labelled_hours": .012,
        "duration_basis": "reconstructed 1/n share of each observed source second"},
        "coverage": [{"animal_id": "001", "label": "foraging", "samples": 41, "seconds": 2, "bouts": 1}]}))
    generate_revision_packet(campaign([primary]), tmp_path)
    rows = read_rows(tmp_path / "revision/source_counts.csv")
    assert next(row["value"] for row in rows if row["field"] == "row_count") == "41"
    assert next(row["value"] for row in rows if row["field"] == "labelled_hours") == "0.012"
    assert all(row["value"] not in {"30.4", "185"} for row in rows)
    assert read_rows(tmp_path / "revision/input_animal_behavior_coverage.csv")[0]["animal_id"] == "001"


def test_links_are_contained_existing_files_and_all_html_is_escaped(tmp_path):
    primary = stage()
    primary["label"] = '<img src=x onerror="alert(1)">'
    primary["error"] = "<script>bad()</script>"
    publication = tmp_path / "stages/primary/publication"
    publication.mkdir(parents=True)
    (publication / "report.html").write_text("verified existing report")
    bad = stage("external")
    bad["artifacts_path"] = "../outside"
    bad["report_html"] = "https://example.org/untrusted"
    manifest = generate_revision_packet(campaign([primary, bad]), tmp_path)
    page = (tmp_path / manifest["report_html"]).read_text()
    assert '<img src=x' not in page and '<script>bad()' not in page
    assert "&lt;script&gt;bad()&lt;/script&gt;" in page
    assert 'href="../stages/primary/publication/report.html"' in page
    assert "example.org" not in page
    assert manifest["stage_artifacts"]["external"] == []
    assert all((tmp_path / item["path"]).is_file() for item in manifest["files"])


def test_synthetic_watermark_and_resume_replace_stale_complete_tables(tmp_path):
    primary = stage()
    first = generate_revision_packet(campaign([primary], demo=True), tmp_path)
    assert DEMO in (tmp_path / first["report_html"]).read_text()
    assert DEMO in (tmp_path / first["manuscript"]).read_text()
    assert all(row["evidence_status"] == "synthetic demonstration" for row in read_rows(tmp_path / "revision/primary_metrics.csv"))
    primary["status"] = "running"
    second = generate_revision_packet(campaign([primary], demo=True), tmp_path)
    assert second["primary_verified"] is False
    assert read_rows(tmp_path / "revision/primary_metrics.csv") == []
    assert not list((tmp_path / "revision").glob(".pending-*"))


def test_empty_plan_still_generates_a_reviewable_packet(tmp_path):
    manifest = generate_revision_packet({"kind": "overnight", "status": "paused", "stages": []}, tmp_path)
    assert manifest["primary_verified"] is False
    assert "evaluation plan is pending" in (tmp_path / manifest["read_me"]).read_text()
    assert (tmp_path / manifest["reviewer_index"]).is_file()


def test_verified_sensor_comparison_is_exported_without_pairing_temporal_stages(tmp_path):
    primary, sensor, temporal = stage(), stage("no-magnetometer"), stage("temporal-15s")
    comparison = deepcopy(primary["result"]["paired_comparisons"][0])
    comparison.update(model_a="no-magnetometer XGBoost", model_b="primary XGBoost")
    result = campaign([primary, sensor, temporal], sensor_comparisons=[
        {"stage_id": "no-magnetometer", "status": "completed", "comparison": comparison},
        {"stage_id": "temporal-15s", "status": "completed", "comparison": comparison}])
    generate_revision_packet(result, tmp_path)
    rows = read_rows(tmp_path / "revision/paired_sensor_differences.csv")
    assert {row["stage_id"] for row in rows} == {"no-magnetometer"}
    assert all(row["baseline_id"] == "primary" and row["status"] == "completed" for row in rows)
    pooled = next(row for row in rows if row["averaging"] == "paired_pooled")
    assert float(pooled["difference"]) == -.02
    assert pooled["model_a"] == "no-magnetometer XGBoost" and pooled["model_b"] == "primary XGBoost"
    evidence = read_rows(tmp_path / "revision/reviewer_evidence.csv")
    assert "revision/paired_sensor_differences.csv" in next(row["artifacts"] for row in evidence if row["reviewer_comments"] == "C41/C25")


def test_unavailable_or_incomplete_sensor_comparison_does_not_fabricate_values(tmp_path):
    primary, unavailable, pending = stage(), stage("no-magnetometer", accuracy=.99), stage("no-vedba", accuracy=.95)
    pending["status"] = "running"
    result = campaign([primary, unavailable, pending], sensor_comparisons=[
        {"stage_id": "no-magnetometer", "status": "unavailable", "error": "Held-out window support differs."},
        {"stage_id": "no-vedba", "status": "completed", "comparison": primary["result"]["paired_comparisons"][0]}])
    generate_revision_packet(result, tmp_path)
    rows = read_rows(tmp_path / "revision/paired_sensor_differences.csv")
    assert len(rows) == 2
    assert all(row["difference"] == "" and row["conditional_lower"] == "" for row in rows)
    by_stage = {row["stage_id"]: row for row in rows}
    assert by_stage["no-magnetometer"]["status"] == "unavailable"
    assert "support differs" in by_stage["no-magnetometer"]["reason"]
    assert by_stage["no-vedba"]["status"] == "pending"
    evidence = read_rows(tmp_path / "revision/reviewer_evidence.csv")
    assert "pairing pending or unavailable" in next(row["status"] for row in evidence if row["reviewer_comments"] == "C41/C25")


def test_current_scope_describes_derived_vedba_without_requesting_an_ablation(tmp_path):
    stages = [stage(name) for name in ("primary", "no-magnetometer", "temporal-15s",
              "temporal-60s", "window-2s", "window-3s")]
    manifest = generate_revision_packet(campaign(stages, status="completed"), tmp_path)
    evidence = read_rows(tmp_path / manifest["reviewer_index"])
    vedba = next(row for row in evidence if row["reviewer_comments"] == "C24/C29")
    assert vedba["required_stages"] == "primary"
    assert vedba["artifacts"] == "revision/manuscript_changes.md"
    assert "separate contribution was not tested" in vedba["response_guidance"]
    assert "no-VeDBA" not in (tmp_path / manifest["manuscript"]).read_text()
    assert {row["stage_id"] for row in read_rows(tmp_path / "revision/paired_sensor_differences.csv")} == {"no-magnetometer"}


def test_saved_eight_stage_scope_retains_vedba_test_and_omits_point_one_second_test(tmp_path):
    stages = [stage(name) for name in ("primary", "no-magnetometer", "no-vedba", "temporal-15s",
              "temporal-60s", "window-2s", "window-3s", "axes-only")]
    manifest = generate_revision_packet(campaign(stages, status="completed"), tmp_path)
    evidence = read_rows(tmp_path / manifest["reviewer_index"])
    vedba = next(row for row in evidence if row["reviewer_comments"] == "C24/C29")
    assert vedba["required_stages"] == "primary; no-vedba"
    assert "no-VeDBA" in (tmp_path / manifest["manuscript"]).read_text()
    short = next(row for row in evidence if row["reviewer_comments"] == "C43/C44/C60")
    assert short["required_stages"] == ""
    assert short["status"] == "No 0.1-second output test in current scope; author wording pending"
    assert short["artifacts"] == "revision/manuscript_changes.md"
    assert "does not establish that the reviewer comments are resolved" in short["response_guidance"]
    assert manifest["withdrawn_stages"] == []
    for path in (manifest["manuscript"], manifest["read_me"], manifest["report_html"]):
        text = (tmp_path / path).read_text()
        assert "No 0.1-second output test is planned" in text
        assert "The optional 0.1-second result" not in text


def test_withdrawn_short_epoch_retains_status_without_numerical_evidence(tmp_path):
    stages = [stage(name) for name in ("primary", "no-magnetometer", "no-vedba", "temporal-15s",
              "temporal-60s", "window-2s", "window-3s", "axes-only")]
    retired = stage("window-0p1s", accuracy=.9999)
    retired.update(status="withdrawn", required=False)
    stages.append(retired)
    original = deepcopy(stages)
    publication = tmp_path / "stages/window-0p1s/publication"
    publication.mkdir(parents=True)
    (publication / "report.html").write_text("Historical saved evidence")
    (tmp_path / "scope_amendment.json").write_text(json.dumps({"kind": "withdraw_0p1s_output"}))
    manifest = generate_revision_packet(campaign(stages, status="completed"), tmp_path)
    assert stages == original
    rows = read_rows(tmp_path / "revision/stage_status.csv")
    short = next(row for row in rows if row["stage_id"] == "window-0p1s")
    assert short["status"] == "withdrawn" and short["verified_complete"] == "False"
    assert "Withdrawn from the current scope" in short["reason"]
    assert "Evaluation is not completed" not in short["reason"]
    assert "window-0p1s" not in {row["stage_id"] for row in read_rows(tmp_path / "revision/sensitivity_metrics.csv")}
    assert manifest["withdrawn_stages"] == ["window-0p1s"]
    assert manifest["pending_required_stages"] == []
    assert any(item["path"] == "scope_amendment.json" for item in manifest["files"])
    assert "withdrawn; historical artifacts" in (tmp_path / manifest["report_html"]).read_text()
    evidence = read_rows(tmp_path / manifest["reviewer_index"])
    reviewer = next(row for row in evidence if row["reviewer_comments"] == "C43/C44/C60")
    assert reviewer["required_stages"] == ""
    assert reviewer["status"] == "0.1-second output test withdrawn; author wording pending"
    for path in (manifest["manuscript"], manifest["read_me"], manifest["report_html"]):
        text = (tmp_path / path).read_text()
        assert "8 active evaluations, 8 with verified numerical results" in text
        assert "not counted as completed" in text
        assert "0.9999" not in text


def test_withdrawn_required_stage_is_still_missing_evidence(tmp_path):
    primary = stage()
    primary["status"] = "withdrawn"
    manifest = generate_revision_packet(campaign([primary]), tmp_path)
    assert manifest["primary_verified"] is False
    assert manifest["pending_required_stages"] == ["primary"]
    assert manifest["withdrawn_stages"] == []
    assert read_rows(tmp_path / "revision/primary_metrics.csv") == []


def test_legacy_short_epoch_results_remain_visible_until_explicit_withdrawal(tmp_path):
    short = stage("window-0p1s")
    short["required"] = False
    manifest = generate_revision_packet(campaign([stage(), short]), tmp_path)
    assert "window-0p1s" in {row["stage_id"] for row in read_rows(tmp_path / "revision/sensitivity_metrics.csv")}
    reviewer = next(row for row in read_rows(tmp_path / manifest["reviewer_index"])
                    if row["reviewer_comments"] == "C43/C44/C60")
    assert reviewer["required_stages"] == "window-0p1s"
    assert reviewer["status"] == "Evidence available; author interpretation pending"
    assert "recorded legacy plan includes a 0.1-second output test" in (tmp_path / manifest["manuscript"]).read_text()


def test_report_publication_retries_a_windows_lock_without_removing_old_report(tmp_path, monkeypatch):
    folder = tmp_path / "revision"
    folder.mkdir()
    report = folder / "stage_status.csv"
    report.write_text("previous complete report")
    original_replace = runtime.os.replace
    attempts, delays = [], []

    def fail_first_report_replacement(source, destination):
        if Path(destination) == report:
            attempts.append(str(source))
            assert report.read_text() == "previous complete report"
            if len(attempts) == 1:
                error = PermissionError(errno.EACCES, "File is temporarily held open", str(source))
                error.winerror = 5
                error.filename2 = str(destination)
                raise error
        return original_replace(source, destination)

    monkeypatch.setattr(runtime.os, "replace", fail_first_report_replacement)
    monkeypatch.setattr(runtime.time, "sleep", delays.append)
    manifest = generate_revision_packet(campaign([stage()]), tmp_path)
    assert len(attempts) == 2 and attempts[0] == attempts[1]
    assert delays == [runtime._WINDOWS_REPLACE_DELAYS[0]]
    assert read_rows(report)[0]["verified_complete"] == "True"
    assert (tmp_path / manifest["report_html"]).is_file()
    assert not list(folder.glob(".pending-*"))
