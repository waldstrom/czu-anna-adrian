"""Scientific report contracts for separate quick and nested-CV evidence.

One test renders a real miniature imported study and fitted model. Other tests
use explicit predictions so the expected paired comparison is independently
checkable, including the Running/Trotting pooling counterexample.
"""
from copy import deepcopy
import json
import xml.etree.ElementTree as ET

import pandas as pd
import pytest

from test_screening import revised_study  # Reuse the real TXT/workbook importer fixture.
from validation_studio import screening, workbench_reports as reports
from validation_studio.metrics import evaluate


LABELS = ["Foraging", "Resting", "Running", "Sleeping", "Trotting", "Vigilance", "Walking"]


def _table(labels, predictions):
    return pd.DataFrame({
        "animal_id": ["DT6"] * len(labels),
        "session_id": ["session_6"] * len(labels),
        "raw_start_row": [10 * i for i in range(len(labels))],
        "raw_end_row": [10 * i + 9 for i in range(len(labels))],
        "window_start_ns": [1_000_000_000 * i for i in range(len(labels))],
        "window_end_ns": [1_000_000_000 * (i + 1) for i in range(len(labels))],
        "bout_ids": [json.dumps([f"bout_{i}"]) for i in range(len(labels))],
        "model": ["xgboost"] * len(labels),
        "fold": [1] * len(labels),
        "label": labels,
        "prediction": predictions,
    })


def _analysis(table, classes, kind="screening"):
    measured = evaluate(table["label"], table["prediction"], None, classes, table)
    return {
        "status": "completed",
        "evaluation_kind": kind,
        "summary": {"input_sha256": "same-source", "outer_folds": 1,
                    "modelled_classes": classes, "elapsed_seconds": 1.5},
        "folds": [{"fold": 1, "train_row_hash": "train-partition", "test_row_hash": "test-partition",
                   "train_animals": ["DT1", "DT2"], "test_animals": ["DT6"],
                   "train_windows": 14, "test_windows": len(table), "isolation": {"passed": True}}],
        "metrics": {"xgboost": {"pooled": measured, "per_animal": [{"animal_id": "DT6", **measured}],
                                "bootstrap": {"intervals": {}}}},
    }


@pytest.fixture
def paired_screens(tmp_path):
    """The seven-class model confuses only Running and Trotting.

    Its apparent seven-class deficit disappears after both models are mapped
    to the six-class task. A raw 1.0 minus 5/7 comparison would be incorrect.
    """
    baseline_predictions = ["Trotting" if label == "Running" else "Running" if label == "Trotting" else label for label in LABELS]
    baseline = _table(LABELS, baseline_predictions)
    pooled_labels = ["Fast locomotion" if label in {"Running", "Trotting"} else label for label in LABELS]
    pooled = _table(pooled_labels, pooled_labels)
    stages = []
    for name, table, pooling in (("local", baseline, "off"), ("pooled", pooled, "locomotion")):
        folder = tmp_path / "screening" / name
        folder.mkdir(parents=True)
        table.to_csv(folder / "predictions_oof.csv", index=False)
        classes = sorted(set(table["label"]))
        stages.append({"id": name, "label": name, "classes": len(classes), "expected_outer_folds": 7,
                       "config": {"label_pooling": pooling},
                       "screening": {"status": "completed", "verified": True,
                                     "artifacts_path": f"screening/{name}", "report_html": f"screening/{name}/index.html",
                                     "result": _analysis(table, classes)},
                       "cv": {"status": "pending", "artifacts_path": f"cv/{name}"}})
    return stages[1], stages[0], tmp_path


def test_real_screening_page_has_measured_charts_and_escaped_identifiers(revised_study, tmp_path):
    path, config, _, _ = revised_study
    folder = tmp_path / "real-report"
    analysis = screening.run_screening(path, config, folder, ["DT6", "DT7"])
    analysis["experiment_label"] = 'Context <script>alert("title")</script>'
    analysis["warnings"].append({"message": 'Sensor <img src=x onerror="alert(1)"> needs review'})
    analysis["metrics"]["xgboost"]["per_animal"][0]["animal_id"] = 'DT6<svg onload="alert(2)">'
    rendered = reports.write_phase_report(analysis, config, folder, "screening", demo=True)
    page = (folder / rendered["report_html"]).read_text(encoding="utf-8")
    assert rendered["evaluation_kind"] == "screening"
    assert "SYNTHETIC DEMONSTRATION" in page
    assert "Exploratory screening" in page and "no inner tuning or bootstrap intervals" in page
    assert "cannot confirm or reject a hypothesis conclusively" in page
    assert 'aria-label="Confusion matrix:' in page
    assert 'aria-label="Per-class precision, recall and F1"' in page
    assert 'href="predictions_oof.csv"' in page and 'href="screening.json"' in page
    assert "&lt;script&gt;" in page and "&lt;img" in page and "DT6&lt;svg" in page
    assert "<script>" not in page and "<img src=x" not in page and "DT6<svg" not in page
    assert "Conditional animal-bootstrap intervals" not in page


def test_absent_class_remains_visible_with_na_confusion_percentage():
    markup = reports._confusion({"labels": ["Running", "Sleeping"], "matrix": [[2, 0], [0, 0]]})
    diagram = ET.fromstring(markup)
    absent_cells = [g for g in diagram.findall("g") if "Sleeping: no held-out targets" == g.findtext("title")]
    assert len(absent_cells) == 2
    assert all([t.text for t in cell.findall("text")] == ["0", "n/a"] for cell in absent_cells)


def test_paired_pooled_comparison_recomputes_both_models_in_six_class_space(paired_screens):
    current, baseline, out = paired_screens
    assert current["screening"]["result"]["metrics"]["xgboost"]["pooled"]["macro_f1"] == 1
    assert baseline["screening"]["result"]["metrics"]["xgboost"]["pooled"]["macro_f1"] == pytest.approx(5 / 7)
    matched = reports._matched(current, baseline, out, "screening")
    assert matched["status"] == "matched"
    assert matched["label_space"] == "six pooled classes"
    assert matched["matched_windows"] == 7
    assert matched["candidate_metrics"]["macro_f1"] == matched["baseline_metrics"]["macro_f1"] == 1
    assert matched["macro_f1"] == matched["accuracy"] == 0
    classes = {row["label"]: row for row in matched["per_class"]}
    assert len(classes) == 6 and classes["Fast locomotion"]["support"] == 2
    assert "Running" not in classes and "Trotting" not in classes


@pytest.mark.parametrize("mismatch", ["target", "partition", "source", "truth", "duplicate"])
def test_matched_comparison_refuses_incompatible_targets_and_partitions(paired_screens, mismatch):
    current, baseline, out = paired_screens
    path = out / "screening" / "pooled" / "predictions_oof.csv"
    if mismatch in {"target", "truth", "duplicate"}:
        frame = pd.read_csv(path)
        if mismatch == "target":
            frame.loc[0, "window_end_ns"] += 1
        elif mismatch == "truth":
            frame.loc[0, "label"] = "Resting"
        else:
            frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
        frame.to_csv(path, index=False)
    elif mismatch == "partition":
        current["screening"]["result"]["folds"][0]["train_row_hash"] = "another-training-partition"
    else:
        current["screening"]["result"]["summary"]["input_sha256"] = "another-source"
    assert reports._matched(current, baseline, out, "screening")["status"] == "unmatched"


def test_overview_keeps_screening_out_of_pending_cv_and_escapes_review_notes(paired_screens):
    current, baseline, out = paired_screens
    current["label"] = 'Pooled <script>alert("stage")</script>'
    result = {"stages": [baseline, current], "comparison_specs": [{"stage_id": "pooled", "baseline_id": "local"}],
              "controls": {"stages": {"pooled": {"decision": "inconclusive", "note": 'Anna: <img src=x onerror="oops"> & revisit'}},
                           "history": [{"action": "decision", "note": "<script>history</script>"}]}}
    output = reports.write_workbench_report(result, out)
    page = (out / output["report_html"]).read_text(encoding="utf-8")
    rows = pd.read_csv(out / output["overall_csv"])
    comparisons = json.loads((out / output["comparisons_json"]).read_text(encoding="utf-8"))
    assert rows.loc[rows.phase.eq("screening"), "macro_f1"].notna().all()
    assert rows.loc[rows.phase.eq("cv"), "macro_f1"].isna().all()
    assert next(row for row in comparisons if row["phase"] == "screening")["status"] == "matched"
    assert next(row for row in comparisons if row["phase"] == "cv")["status"] == "pending"
    assert "&lt;script&gt;" in page and "&lt;img" in page and "&amp; revisit" in page
    assert "<script>" not in page and "<img src=x" not in page


def test_invalid_completed_evidence_cannot_fall_back_to_old_partial_scores(paired_screens):
    current, baseline, out = paired_screens
    record = current["screening"]
    record.update(status="failed", verified=False, integrity_failure=True,
                  partial_result=deepcopy(record["result"]), partial_report_html="screening/pooled/stale.html")
    result = {"stages": [baseline, current], "comparison_specs": [{"stage_id": "pooled", "baseline_id": "local"}]}
    output = reports.write_workbench_report(result, out)
    rows = pd.read_csv(out / output["overall_csv"])
    page = (out / output["report_html"]).read_text(encoding="utf-8")
    unavailable = rows.loc[rows.phase.eq("screening") & rows.stage.eq("pooled"), "macro_f1"]
    assert unavailable.isna().all()
    assert "screening/pooled/index.html" not in page and "screening/pooled/stale.html" not in page
    assert reports._matched(current, baseline, out, "screening")["status"] == "pending"


def test_partial_and_temporal_reports_describe_scope_without_final_intervals(tmp_path):
    table = _table(["Running", "Walking"], ["Walking", "Walking"])
    analysis = _analysis(table, LABELS, "partial_cv")
    analysis.update(status="partial", limitations=[])
    analysis["summary"].update(expected_outer_folds=5, strategy="blocked_time")
    analysis["metrics"]["xgboost"]["bootstrap"]["intervals"] = {"macro_f1": {"lower": 0, "upper": 1}}
    config = {"features": {"window_seconds": 1}, "tuning": {"trials": 24},
              "validation": {"strategy": "blocked_time", "n_splits": 5, "inner_splits": 3}}
    rendered = reports.write_phase_report(analysis, config, tmp_path, "cv")
    page = (tmp_path / rendered["report_html"]).read_text(encoding="utf-8")
    assert "Partial nested CV" in page and "1 of 5 folds" in page
    assert "Within-animal temporal sensitivity" in page
    assert "do not measure generalization to unseen animals" in page
    assert "1 evaluated animals" in page
    assert "No test support:" in page and "Sleeping" in page
    assert "Conditional animal-bootstrap intervals" not in page
    assert "Fixed screening parameters and scope" not in page
