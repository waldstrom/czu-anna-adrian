"""Run-specific prose must remain bound to measured, completed evidence."""
from copy import deepcopy
import csv
import json
from pathlib import Path

import pytest

from validation_studio import manuscript
from validation_studio.engine import default_config
from validation_studio.runtime import digest


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analysis_record(folder, *, accuracy=.8, magnetometer=True, vedba=True, strategy="leave_one_animal_out"):
    config = default_config()
    config.update(input_stage="raw", animal_id_policy="logger_individual_suffix")
    config["metadata"] = {"sampling_hz_confirmed": False, "raw_column_provenance_confirmed": False}
    config["features"].update(include_magnetometer=magnetometer, include_vedba=vedba)
    config["validation"].update(strategy=strategy, block_seconds=23)
    config["tuning"]["trials"] = 1
    config["models"] = ["xgboost"]
    summary = {"row_count": 700, "animal_count": 7, "outer_folds": 7,
        "labelled_hours": 700/10/3600, "modelling_hours": 700/10/3600,
        "excluded_other_rows": 0, "input_sha256": "f"*64, "timestamp_reconstructed": False}
    class_rows = [
        {"label": "foraging", "support": 35, "precision": .75, "recall": .8, "f1": .774,
         "auc_ovr": .91, "average_precision": .88, "animals": 7, "bouts": 14},
        {"label": "resting", "support": 35, "precision": .85, "recall": .8, "f1": .824,
         "auc_ovr": .89, "average_precision": .86, "animals": 7, "bouts": 14},
        {"label": "running", "support": 0, "precision": None, "recall": None, "f1": None,
         "auc_ovr": None, "average_precision": None, "animals": 0, "bouts": 0},
    ]
    matrix = {"labels": [row["label"] for row in class_rows], "matrix": [[28,7,0],[7,28,0],[0,0,0]],
              "normalised": [[.8,.2,0],[.2,.8,0],[None,None,None]]}
    model = {"pooled": {"n_windows": 70, "accuracy": accuracy, "macro_f1": .799, "mcc": .6,
        "kappa": .6, "auc_ovr_macro": .9, "average_precision_macro": .87,
        "auc_eligible_classes": 2, "per_class": class_rows, "confusion_matrix": matrix},
        "per_animal": [{"animal_id": name, "accuracy": accuracy, "n_windows": 10} for name in ["001","NA","DT3","DT4","DT5","DT6","DT7"]],
        "bootstrap": {"animals": 7, "repeats": 100, "intervals": {
            "accuracy": {"lower": .61, "upper": .91, "level": .95},
            "macro_f1": {"lower": .60, "upper": .90, "level": .95}}}}
    audit = {"ok": True, "errors": [], "summary": summary,
        "animals": [{"animal_id": name, "rows": 100, "seconds": 10, "sessions": 1}
                    for name in ["001","NA","DT3","DT4","DT5","DT6","DT7"]],
        "identity": {"policy": "logger_individual_suffix", "crosswalk": [{"source_animal_id": "032_DT3", "animal_id": "DT3", "logger_id": "032", "rows": 100}]}}
    check = {"raw_split": {"passed": True}, "training_features": {"passed": True}, "validation_features": {"passed": True}, "within_outer_training": True}
    isolation = {"outer": [{"raw_split": {"passed": True}, "training_features": {"passed": True}, "test_features": {"passed": True},
        "inner": [deepcopy(check) for _ in range(3)]} for _ in range(7)]}
    write_json(folder / "config.json", config)
    write_json(folder / "audit.json", audit)
    write_json(folder / "partition_isolation.json", isolation)
    write_json(folder / "identity_crosswalk.json", audit["identity"])
    write_json(folder / "metrics_summary.json", {"xgboost": model})
    write_json(folder / "split_summary.json", {"folds": 7})
    write_csv(folder / "feature_definitions.csv", [{"feature": "acc_x_mean", "formula": "arithmetic mean", "units": "g"}])
    write_csv(folder / "metrics_per_class.csv", class_rows)
    write_csv(folder / "metrics_per_animal.csv", model["per_animal"])
    write_csv(folder / "tuning_trials.csv", [{"model": "xgboost", "outer_fold": fold, "phase": "evaluation", "value": .7} for fold in range(7)])
    write_csv(folder / "timings.csv", [{"model": "xgboost", "fold": fold, "tuning_seconds": 2,
        "fit_seconds": .5, "inference_seconds": .1, "train_windows": 60, "test_windows": 10} for fold in range(7)]
        + [{"model": "xgboost", "fold": "final", "tuning_seconds": 2000, "fit_seconds": 1000,
            "inference_seconds": 0, "train_windows": 70, "test_windows": 0}])
    return {"status": "completed", "summary": summary, "metrics": {"xgboost": model},
        "folds": [{"inner_folds": [{}, {}, {}]} for _ in range(7)], "limitations": [],
        "artifacts": [{"filename": p.relative_to(folder).as_posix(), "sha256": digest(p)} for p in sorted(folder.rglob("*")) if p.is_file()]}, config


def completed_fixture(root, *, campaign=False, demo=False):
    root.mkdir(parents=True, exist_ok=True)
    out = root / "artifacts"
    if campaign:
        scenarios = []
        for name, accuracy, flags, strategy in [
            ("baseline", .8, (True,True), "leave_one_animal_out"),
            ("without-both", .85, (False,False), "leave_one_animal_out"),
            ("periods", .99, (True,True), "blocked_time")]:
            record, config = analysis_record(out / "scenarios" / name, accuracy=accuracy,
                magnetometer=flags[0], vedba=flags[1], strategy=strategy)
            scenarios.append({"id": name, "label": name, "status": "completed", "config": config,
                "result": record, "artifacts_path": "scenarios/" + name,
                "groups": ["sensor_ablation"] if name == "without-both" else []})
        paired = [{"comparison_id": "baseline-v-"+name, "baseline_id": "baseline", "scenario_id": name,
            "family": family, "model": "xgboost", "metric": "accuracy", "estimate": effect, "lower": -.08,
            "upper": -.01, "valid_bootstrap_draws": 100, "common_samples": 500, "n_animals": 7}
            for name,family,effect in [("without-both","sensor_ablation",-.05),("periods","temporal_holdout",.99)]]
        support = [{"comparison_id": row["comparison_id"], "baseline_id": "baseline", "scenario_id": row["scenario_id"],
            "model": "xgboost", "common_samples": 500, "common_seconds": 50,
            "paired_eligible": row["scenario_id"] != "periods", "same_test_groups": row["scenario_id"] != "periods"} for row in paired]
        write_csv(out / "paired_effects.csv", paired)
        write_csv(out / "support_comparisons.csv", support)
        write_csv(out / "scenario_metrics.csv", [{"scenario_id": row["id"], "model": "xgboost", "accuracy": row["result"]["metrics"]["xgboost"]["pooled"]["accuracy"]} for row in scenarios])
        analysis = {"status": "completed", "kind": "campaign", "baseline_id": "baseline", "scenarios": scenarios,
            "summary": {"input_sha256": "f"*64}, "artifacts": [{"filename": p.name, "sha256": digest(p)} for p in out.glob("*.csv")]}
        config = scenarios[0]["config"]
    else:
        analysis, config = analysis_record(out)
    figure = out / "publication/figures/F04.png"
    figure.parent.mkdir(parents=True, exist_ok=True)
    figure.write_bytes(b"synthetic test artifact only")
    pub = {"generated_at": "2026-12-10T00:00:00Z", "figures": [
        {"id": "F04", "title": "Confusion matrix", "status": "generated", "reviewer_ids": ["R16"],
         "caption": "Saved baseline count matrix.", "files": {"png": "publication/figures/F04.png"},
         **({"source_run": "scenarios/baseline"} if campaign else {})},
        {"id": "F03", "title": "Feature importance", "status": "pending", "reason": "No completed importance analysis", "files": {}}
    ], "tables": [], "files": [{"path": "publication/figures/F04.png", "sha256": digest(figure)}]}
    write_json(root / "status.json", {"id": root.name, "status": "completed", "demo": demo, "analysis_completed_at": "2026-12-10T00:00:00Z"})
    write_json(root / "request.json", {"config": config, "demo": demo, "dataset": {"filename": "fixture.csv", "sha256": "f"*64}})
    write_json(root / "analysis_result.json", analysis)
    write_json(root / "result.json", {**analysis, "publication": pub})
    return root


def test_full_comment_sources_measured_prose_and_undefined_metrics(tmp_path):
    root = completed_fixture(tmp_path / "run")
    review = manuscript.build_manuscript_review(root)
    assert len(review["comments"]) == 54
    assert {x["id"] for x in review["comments"]} == {f"R{i:02d}" for i in range(1,33)} | {f"AR{i:02d}" for i in range(1,23)}
    assert len(review["edits"]) == 58 and len(review["run_paragraphs"]) == 10
    assert all(not x["resolved"] for x in review["comments"])
    original, additional, _ = manuscript._catalogs()
    before = {x["id"]: x["before"] for x in original["edits"] + additional["proposed_edits"]}
    assert all(row["before"] == before[row["id"]] for row in review["edits"])
    edits = {row["id"]: row for row in review["edits"]}
    assert "Accuracy was 80.00%" in edits["E18"]["after"]
    assert "61.00%–91.00%" in edits["E18"]["after"]
    assert "AUC 0.9000" in edits["E18"]["after"]
    assert "running: support 0" in edits["E19"]["after"]
    assert "precision not estimable / not recorded" in edits["E19"]["after"]
    assert review["summary"]["model_metrics"][0]["per_class"][-1]["precision"] is None
    assert "No Other class had observed retained test support" in edits["E23"]["after"]
    assert "nominal sample-count duration" in edits["E07"]["after"]
    assert "not confirmed" in edits["E07"]["after"]
    assert "DT individual suffix" in edits["E07"]["after"]
    assert "Raw-column provenance was not confirmed" in edits["E08"]["after"]
    assert "configured 23-s" in edits["AD13"]["after"]
    assert "001" in review["animal_ids"] and "NA" in review["animal_ids"]
    assert review["timing_summary"][0]["tuning_seconds"] == 14
    assert review["timing_summary"][0]["fit_seconds"] == 3.5
    assert any(row["id"] == "F04" and row["url"] for row in review["figures"])
    assert any(row["id"] == "F03" and row["url"] is None for row in review["figures"])


def test_multitemporal_manuscript_prose_keeps_target_and_context_distinct(tmp_path):
    from validation_studio.features import feature_spec
    folder = tmp_path / "context"
    record, config = analysis_record(folder)
    config["timestamp_policy"] = "uniform_within_second"
    config["features"]["multitemporal"] = "context_v1"
    write_json(folder / "config.json", config)
    # The full heterogeneous schema is handled by pandas as in the engine.
    import pandas as pd
    pd.DataFrame(feature_spec(config)).to_csv(folder / "feature_definitions.csv", index=False)
    primary = {"id": "context-1s", "label": "Temporal context", "result": record,
               "config": config, "folder": folder, "artifacts_path": "."}
    sections = manuscript._sections(primary, [primary], record, folder, {}, True)
    text = sections["text"]
    assert "104 candidate" in text["processing"]
    assert "49 local" in text["processing"] and "55 duration-weighted" in text["processing"]
    assert "static estimator and sample-index filtering remained unchanged" in text["features"]
    assert "unchanged Other policy" in text["features"]
    assert "3-, 10- and 30-second" in text["prediction_resolution"]
    assert "not independent observations" in text["prediction_resolution"]


def test_fingerprint_changes_for_evidence_drafts_and_metadata_but_not_output_bookkeeping(tmp_path, monkeypatch):
    root = completed_fixture(tmp_path / "run")
    original = manuscript.build_manuscript_review(root)
    result = json.loads((root / "result.json").read_text())
    result["manuscript"] = {"source_fingerprint": original["source_fingerprint"]}
    result["publication"]["generated_at"] = "2099-01-01T00:00:00Z"
    write_json(root / "result.json", result)
    assert manuscript.build_manuscript_review(root)["source_fingerprint"] == original["source_fingerprint"]
    with monkeypatch.context() as patch:
        patch.setitem(manuscript._EDIT_SECTIONS, "E18", ["classes"])
        changed = manuscript.build_manuscript_review(root)
        assert changed["source_fingerprint"] != original["source_fingerprint"]
    write_json(root / "artifacts/author_metadata/metadata.json", {"study": {"annotators": "New author-supplied fact"}})
    with pytest.raises(manuscript.ManuscriptReviewError, match="stale"):
        manuscript.build_manuscript_review(root, expected_source_fingerprint=original["source_fingerprint"])
    (root / "artifacts/timings.csv").write_text("changed measured evidence")
    with pytest.raises(ValueError, match="changed or are missing"):
        manuscript.build_manuscript_review(root)


@pytest.mark.parametrize("status", ["running", "failed", "cancelled", "report_failed"])
def test_incomplete_jobs_cannot_populate_study_paragraphs(tmp_path, status):
    root = completed_fixture(tmp_path / "run")
    write_json(root / "status.json", {"id": "run", "status": status})
    with pytest.raises(manuscript.ManuscriptReviewError, match="completed run"):
        manuscript.build_manuscript_review(root)


def test_private_worker_finalization_requires_manuscript_stage_and_complete_evidence(tmp_path):
    root = completed_fixture(tmp_path / "run")
    state = {"id": "run", "status": "running", "progress": {"stage": "manuscript"}}
    write_json(root / "status.json", state)
    # A public read cannot expose a job whose final artifacts are still being
    # written, even when the worker is already preparing its manuscript.
    with pytest.raises(manuscript.ManuscriptReviewError, match="completed run"):
        manuscript.build_manuscript_review(root)
    review = manuscript.build_manuscript_review(root, _publication_finalizing=True)
    assert review["status"] == "ready" and len(review["comments"]) == 54
    for status, stage in [("running", "evaluation"), ("running", "publication"),
                          ("cancelled", "manuscript"), ("failed", "manuscript")]:
        write_json(root / "status.json", {"id": "run", "status": status, "progress": {"stage": stage}})
        with pytest.raises(manuscript.ManuscriptReviewError, match="completed run"):
            manuscript.build_manuscript_review(root, _publication_finalizing=True)
    write_json(root / "status.json", state)
    # The private exception concerns only job orchestration. It must not waive
    # completed analysis/publication evidence or recorded-artifact integrity.
    for filename in ["analysis_result.json", "result.json"]:
        path = root / filename
        original = json.loads(path.read_text())
        write_json(path, {**original, "status": "running"})
        with pytest.raises(manuscript.ManuscriptReviewError, match="completed frozen analysis"):
            manuscript.build_manuscript_review(root, _publication_finalizing=True)
        write_json(path, original)
    (root / "artifacts/timings.csv").write_text("unverified replacement")
    with pytest.raises(ValueError, match="changed or are missing"):
        manuscript.build_manuscript_review(root, _publication_finalizing=True)


def test_campaign_selected_primary_is_distinct_from_saved_baseline_atlas_and_pairwise_support(tmp_path):
    root = completed_fixture(tmp_path / "campaign", campaign=True, demo=True)
    review = manuscript.build_manuscript_review(root, primary_scenario_id="without-both")
    assert review["summary"]["model_metrics"][0]["accuracy"] == .85
    assert review["source_context"]["prespecified_baseline_id"] == "baseline"
    assert len(review["common_support_effects"]) == 1
    assert review["common_support_effects"][0]["scenario_id"] == "without-both"
    edits = {row["id"]: row for row in review["edits"]}
    assert "-5.0000 percentage points" in edits["AD09"]["after"]
    assert "500 shared original" in edits["AD09"]["after"]
    assert "99.0000 percentage points" not in edits["AD09"]["after"]
    assert "No static-acceleration estimate was required" in edits["E08"]["after"]
    assert "centered static-acceleration estimation" not in edits["E08"]["after"]
    assert all(row["after"].startswith(manuscript.DEMO) for row in review["edits"] if row["run_sections"])
    figure = next(row for row in review["figures"] if row["id"] == "F04")
    assert "saved scenario: baseline" in figure["label"]
    assert "without-both" in figure["scope_note"]
    assert any(row.get("path") == "scenarios/without-both/metrics_summary.json" for row in edits["AD11"]["evidence_links"])
    assert "selected scenario (without-both)" in edits["AD11"]["after"]
    assert "Class-specific precision" in edits["E20"]["after"]
    subset = manuscript.build_manuscript_review(root, scenario_ids=["without-both"])
    assert subset["common_support_effects"] == []
    assert subset["source_fingerprint"] != review["source_fingerprint"]
    order = manuscript.build_manuscript_review(root, scenario_ids=["periods", "without-both", "baseline"], primary_scenario_id="without-both")
    assert order["source_fingerprint"] == review["source_fingerprint"]
    with pytest.raises(manuscript.ManuscriptReviewError, match="Unavailable"):
        manuscript.build_manuscript_review(root, scenario_ids=["missing"])


def test_overlapping_replacements_are_blocked_but_different_subparagraphs_remain_compatible(tmp_path):
    review = manuscript.build_manuscript_review(completed_fixture(tmp_path / "run"))
    edits = {row["id"]: row for row in review["edits"]}
    assert "AD03" in edits["E08"]["conflicts_with"]
    assert "AD12" in edits["E21"]["conflicts_with"]
    assert "AD16" in edits["E25"]["conflicts_with"]
    assert "AD16" not in edits["AD15"]["conflicts_with"]
    assert "AD14" not in edits["AD13"]["conflicts_with"]  # contextual insertion versus replacement
    with pytest.raises(manuscript.ManuscriptReviewError, match="overlap"):
        manuscript.render_markdown(review, {"E08": {"status": "accepted"}, "AD03": {"status": "accepted"}})
    with pytest.raises(manuscript.ManuscriptReviewError, match="overlap"):
        manuscript.render_html(review, {"RP08": {"status": "accepted"}, "AD09": {"status": "accepted"}})
    manuscript.render_markdown(review, {"AD15": {"status": "accepted"}, "AD16": {"status": "accepted"}})


def test_exports_preserve_custom_text_and_escape_html_and_support_offline_artifacts(tmp_path):
    review = manuscript.build_manuscript_review(completed_fixture(tmp_path / "run"))
    unsafe = '<img src=x onerror="alert(1)"> custom paragraph'
    choices = {"E18": {"status": "accepted", "text": unsafe, "notes": "Author note"}}
    rendered = manuscript.render_html(review, choices, artifact_prefix="../")
    assert unsafe not in rendered
    assert "&lt;img src=x" in rendered
    assert "../metrics_summary.json" in rendered
    assert "Source locations:" in rendered
    markdown = manuscript.render_markdown(review, choices)
    assert unsafe in markdown and "Author note" in markdown
    assert "## Complete before / after review" in markdown
    assert "### AD22" in markdown and "### AR22" in markdown
    assert "### RP10" in markdown
    with pytest.raises(manuscript.ManuscriptReviewError, match="fixed"):
        manuscript.render_html(review, {}, artifact_prefix="../../../../")
    with pytest.raises(manuscript.ManuscriptReviewError, match="HTTP"):
        manuscript.render_html(review, {}, base_url="javascript:alert(1)")


def test_changed_publication_artifact_and_blocking_saved_audit_stop_generation(tmp_path):
    root = completed_fixture(tmp_path / "run")
    (root / "artifacts/publication/figures/F04.png").write_bytes(b"unrecorded altered chart")
    with pytest.raises(manuscript.ManuscriptReviewError, match="publication artifact changed"):
        manuscript.build_manuscript_review(root)
    other = completed_fixture(tmp_path / "blocked")
    audit_path = other / "artifacts/audit.json"
    audit = json.loads(audit_path.read_text()); audit.update(ok=False, errors=[{"code": "timestamps"}])
    write_json(audit_path, audit)
    analysis_path = other / "analysis_result.json"
    analysis = json.loads(analysis_path.read_text())
    next(row for row in analysis["artifacts"] if row["filename"] == "audit.json")["sha256"] = digest(audit_path)
    write_json(analysis_path, analysis)
    with pytest.raises(manuscript.ManuscriptReviewError, match="blocking errors"):
        manuscript.build_manuscript_review(other)


def test_reconstructed_subsecond_grid_is_an_explicit_method_assumption(tmp_path):
    root = completed_fixture(tmp_path / "campaign", campaign=True)
    path = root / "analysis_result.json"
    analysis = json.loads(path.read_text())
    for scenario in analysis["scenarios"]:
        scenario["result"]["summary"]["timestamp_reconstructed"] = True
    write_json(path, analysis)
    review = manuscript.build_manuscript_review(root)
    edits = {row["id"]: row for row in review["edits"]}
    assert "Subsecond timestamps were explicitly reconstructed" in edits["E07"]["after"]
    assert "equally spaced" in edits["E07"]["after"]
    assert "reconstructed time grid" in edits["AD09"]["after"]
    assert "original annotated sample times" not in edits["AD09"]["after"]
