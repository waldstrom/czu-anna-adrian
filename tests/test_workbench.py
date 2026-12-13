"""Screen-first ordering, immutable phase evidence and scientific scheduling."""
from copy import deepcopy
from pathlib import Path
import sys
import types

import numpy as np
import pandas as pd
import pytest

from validation_studio import engine, screening, workbench
from validation_studio.features import extract_features
from validation_studio.metrics import evaluate
from validation_studio.overnight import fingerprint
from validation_studio.runtime import digest, read_json, write_json


@pytest.fixture
def source(tmp_path):
    labels = ["0", "Foraging", "Resting", "Running", "Sleeping", "Trotting", "Vigilance", "Walking", "0"]
    start = pd.Timestamp("2024-08-13T12:00:00.023Z")
    rows = []
    for animal in range(1, 8):
        for index in range(len(labels) * 30):
            rows.append({"Animal_ID": f"DT{animal}", "Recording_ID": f"rec_DT{animal}",
                "Timestamp": (start + pd.Timedelta(index * 100, unit="ms")).isoformat(),
                "Category": labels[index // 30], "Acc_x": .1 + np.sin(index / 5), "Acc_y": .2 + np.cos(index / 9),
                "Acc_z": 1., "Mag_x": 20., "Mag_y": 30. + np.sin(index / 11), "Mag_z": 40.})
    path = tmp_path / "source.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    config = {"columns": {"animal_id": "Animal_ID", "session": "Recording_ID", "timestamp": "Timestamp",
        "label": "Category", "acc_x": "Acc_x", "acc_y": "Acc_y", "acc_z": "Acc_z", "mag_x": "Mag_x", "mag_y": "Mag_y", "mag_z": "Mag_z"},
        "timestamp_format": "ISO8601", "timestamp_policy": "exact_elapsed", "unlabelled_policy": "context_only", "input_stage": "raw"}
    dataset = {"id": "a"*32, "filename": path.name, "sha256": digest(path), "demo": True,
        "profile": {"recognized": True, "config": config}}
    return path, dataset


@pytest.fixture
def queue(source, tmp_path, monkeypatch):
    path, dataset = source
    # Exercise the explicit all-CV override with fake phase reports.
    plan = workbench.build_plan(path, dataset, options={"smart_cv": False})
    directory = tmp_path / "run"
    workbench.initialize_run(directory, path, dataset, plan)
    frame, audit = engine._prepare(path, plan["config"])
    batch = extract_features(frame, plan["config"])
    folds = [engine._fold_summary(fold, plan["config"]) for fold in engine._folds(frame, plan["config"])]
    calls, pages = [], []
    hook = {"after": None}

    def fit(path, config, folder, heldout_animals=None, progress=None, **kwargs):
        folder = Path(folder)
        phase, identifier = folder.parent.name, folder.name
        folder.mkdir(parents=True, exist_ok=True)
        calls.append((phase, identifier))
        if progress:
            progress({"stage": "features", "message": "Fixture features", "completed": 0, "total": 1})
        table = batch.meta.copy()
        if phase == "screening":
            table = table.loc[table["animal_id"].isin(heldout_animals)].copy()
            train = frame.loc[~frame["_animal"].isin(heldout_animals)]
            test = frame.loc[frame["_animal"].isin(heldout_animals)]
            active_folds = [{"fold": 1, "train_animals": sorted(train["_animal"].unique()),
                "test_animals": sorted(test["_animal"].unique()), "train_row_hash": engine._row_digest(train), "test_row_hash": engine._row_digest(test)}]
            table["fold"] = 1
        else:
            table["fold"] = table["animal_id"].str[2:].astype(int)
            active_folds = deepcopy(folds)
        table["prediction"] = table["label"]
        table["model"] = "xgboost"
        if config["label_pooling"] == "locomotion":
            table[["label", "prediction"]] = table[["label", "prediction"]].replace({"Running": "Fast locomotion", "Trotting": "Fast locomotion"})
        table.to_csv(folder / "predictions_oof.csv", index=False)
        labels = sorted(table["label"].unique())
        result = {"status": "completed", "evaluation_kind": "screening" if phase == "screening" else "nested_cv",
            "summary": {"input_sha256": digest(path), "outer_folds": len(active_folds)}, "folds": active_folds,
            "metrics": {"xgboost": {"pooled": evaluate(table["label"], table["prediction"], None, labels),
                "per_animal": [{"animal_id": animal, **evaluate(part["label"], part["prediction"], None, labels)} for animal, part in table.groupby("animal_id")]}},
            "artifacts": [{"filename": "predictions_oof.csv", "sha256": digest(folder / "predictions_oof.csv")}]}
        for name in workbench._required_phase_files({"config": config}, phase, result) - {"analysis_result.json", "predictions_oof.csv"}:
            asset = folder / name
            asset.parent.mkdir(parents=True, exist_ok=True)
            asset.write_text("fixture artifact")
            result["artifacts"].append({"filename": name, "sha256": digest(asset)})
        write_json(folder / "report.json", result)
        if hook["after"]:
            hook["after"](phase, identifier)
        return result

    def phase_report(analysis, config, folder, phase, **kwargs):
        pages.append((phase, Path(folder).name))
        (Path(folder) / "index.html").write_text("<h1>Fixture phase report</h1>")
        return {"report_html": "index.html"}

    def packet(result, out):
        folder = Path(out) / "workbench"
        folder.mkdir(exist_ok=True)
        (folder / "index.html").write_text("<h1>Fixture overview</h1>")
        return {"report_html": "workbench/index.html"}

    def publish(analysis, config, folder, request, metadata):
        (Path(folder) / "publication.html").write_text("<h1>Fixture CV publication</h1>")
        return {"publication": {"report_html": "publication.html"}}

    fake = types.ModuleType("validation_studio.workbench_reports")
    fake.write_phase_report, fake.write_workbench_report = phase_report, packet
    monkeypatch.setitem(sys.modules, "validation_studio.workbench_reports", fake)
    monkeypatch.setattr(screening, "run_screening", fit)
    monkeypatch.setattr(engine, "run_validation", fit)
    monkeypatch.setattr("validation_studio.worker.publish_single", publish)
    return {"directory": directory, "plan": plan, "calls": calls, "pages": pages, "hook": hook,
            "fit": fit, "source": path, "phase_report": phase_report, "fake": fake}


def test_default_paper_budget_and_one_representative_holdout(source):
    plan = workbench.build_plan(*source)
    assert [s["id"] for s in plan["stages"]] == list(workbench.DEFAULT_IDS)
    assert plan["screening"]["tuning_trials"] == 0
    assert plan["screening"]["fits_per_model"] == 1
    assert len(plan["screening"]["animal_ids"]) == 1
    assert plan["workload"] == {"screening_model_fits": 20, "cv_model_fits": 5180,
        "final_model_fits": 740, "upper_bound_before_selection": True, "duration_guaranteed": False}
    assert plan["options"]["smart_cv"] is True
    assert len(plan["paper_specs"]) == 20
    assert all(stage["config"]["deployment"]["fit_final"] for stage in plan["stages"])
    assert plan["options"]["auto_cv"] is True


def test_reviewer_catalog_can_be_rerun_on_continuous_input(source):
    selected = [s["id"] for s in workbench.catalog() if s["family"] == "reviewer"]
    plan = workbench.build_plan(*source, options={"experiment_ids": selected})
    by_id = {s["id"]: s for s in plan["stages"]}
    assert by_id["primary"]["config"]["models"] == ["xgboost", "random_forest"]
    assert by_id["temporal-15s"]["config"]["validation"]["strategy"] == "blocked_time"
    assert by_id["temporal-15s"]["expected_outer_folds"] == 5
    assert by_id["window-3s"]["config"]["features"]["window_seconds"] == 3
    assert all(s["config"]["unlabelled_policy"] == "context_only" for s in plan["stages"])
    assert all(s["config"]["features"]["multitemporal"] == "off" for s in plan["stages"])
    assert plan["comparisons"] == [{"stage_id": identifier, "baseline_id": "primary"}
        for identifier in ("no-magnetometer",)]


def test_sensor_comparisons_prefer_local_when_both_references_are_selected(source):
    plan = workbench.build_plan(*source, options={"experiment_ids": ["primary", "local",
        "no-magnetometer"]})
    assert plan["comparisons"] == [{"stage_id": identifier, "baseline_id": "local"}
        for identifier in ("no-magnetometer",)]


def test_all_screens_and_pages_precede_any_cv(queue):
    assert workbench.execute(queue["directory"]) == 0
    expected = [(phase, name) for phase in ("screening", "cv") for name in workbench.DEFAULT_IDS]
    assert queue["calls"] == expected
    assert queue["pages"] == expected
    result = read_json(queue["directory"] / "result.json")
    assert result["status"] == "completed"
    assert all(s[p]["verified"] for s in result["stages"] for p in workbench.PHASES)
    assert all(s["screening"]["completed_folds"] == 1 and s["cv"]["completed_folds"] == 7 for s in result["stages"])
    queue["calls"].clear()
    assert workbench.execute(queue["directory"]) == 0
    assert queue["calls"] == []


def test_manual_cv_and_skips_leave_other_screens_running(queue):
    directory = queue["directory"]
    before = (directory / "artifacts/workbench_plan.json").read_bytes()
    workbench.apply_control(directory, {"action": "set_auto_cv", "auto_cv": False})
    workbench.apply_control(directory, {"action": "skip", "stage_id": "context", "phase": "screening"})
    workbench.apply_control(directory, {"action": "queue_cv", "stage_id": "motion"})
    assert workbench.execute(directory) == 0
    assert queue["calls"] == [("screening", name) for name in workbench.DEFAULT_IDS if name != "context"] + [("cv", "motion")]
    result = read_json(directory / "result.json")
    assert result["status"] == "paused"
    assert before == (directory / "artifacts/workbench_plan.json").read_bytes()
    assert len(read_json(directory / "controls.json")["history"]) == 3


def test_resume_paused_screen_takes_next_slot_during_cv(queue):
    directory = queue["directory"]
    workbench.apply_control(directory, {"action": "pause", "stage_id": "gait", "phase": "screening"})
    def after(phase, identifier):
        if (phase, identifier) == ("cv", "local"):
            workbench.apply_control(directory, {"action": "resume", "stage_id": "gait", "phase": "screening"})
    queue["hook"]["after"] = after
    assert workbench.execute(directory) == 0
    first_cv = queue["calls"].index(("cv", "local"))
    assert queue["calls"][first_cv+1] == ("screening", "gait")
    assert queue["calls"].count(("screening", "gait")) == 1


def test_decisions_cannot_change_frozen_model_configuration(queue):
    directory = queue["directory"]
    original = fingerprint(read_json(directory / "request.json")["plan"])
    workbench.apply_control(directory, {"action": "decision", "stage_id": "motion", "decision": "promising", "note": "Check running bouts with Anna."})
    workbench.apply_control(directory, {"action": "prioritize", "stage_id": "gait"})
    controls = read_json(directory / "controls.json")
    assert controls["stages"]["motion"]["note"] == "Check running bouts with Anna."
    assert controls["order"][0] == "gait"
    assert fingerprint(read_json(directory / "request.json")["plan"]) == original
    with pytest.raises(ValueError, match="Invalid experiment control"):
        workbench.apply_control(directory, {"action": "queue_cv", "stage_id": "motion", "trials": 2})


def test_changed_evidence_is_withheld_and_not_silently_refit(queue):
    directory = queue["directory"]
    workbench.execute(directory)
    (directory / "artifacts/screening/local/predictions_oof.csv").write_text("corrupt")
    queue["calls"].clear()
    assert workbench.execute(directory) == 2
    local = read_json(directory / "result.json")["stages"][0]["screening"]
    assert local["integrity_failure"] and not local["verified"]
    assert "result" not in local and "report_html" not in local
    assert not queue["calls"]


@pytest.mark.parametrize("field,value", [("expected_outer_folds", 1), ("classes", 1),
    ("label", "Unregistered analysis"), ("artifacts_path", "screening/local")])
def test_resume_rejects_changed_completion_requirements_and_paths(queue, field, value):
    directory = queue["directory"]
    workbench.execute(directory)
    result = read_json(directory / "result.json")
    target = result["stages"][0]["cv"] if field == "artifacts_path" else result["stages"][0]
    target[field] = value
    write_json(directory / "result.json", result)
    queue["calls"].clear()
    with pytest.raises(ValueError, match="differs from its frozen plan"):
        workbench.execute(directory)
    assert not queue["calls"]


def test_failed_phase_verification_withholds_partial_and_publication_evidence(queue):
    directory = queue["directory"]
    workbench.execute(directory)
    result = read_json(directory / "result.json")
    phase = result["stages"][0]["cv"]
    phase.update(partial_result=phase["result"], partial_report_html="cv/local/partial/index.html")
    write_json(directory / "result.json", result)
    (directory / "artifacts/cv/local/predictions_oof.csv").write_text("corrupt")
    queue["calls"].clear()
    assert workbench.execute(directory) == 2
    phase = read_json(directory / "result.json")["stages"][0]["cv"]
    assert phase["integrity_failure"] and not phase["verified"]
    assert not {"result", "report_html", "partial_result", "partial_report_html",
        "publication_report_html", "completed_folds"} & set(phase)
    assert not queue["calls"]


def test_render_failure_retries_saved_fit_without_refitting(queue):
    failed = {"once": False}
    def render(analysis, config, folder, phase, **kwargs):
        if phase == "screening" and Path(folder).name == "local" and not failed["once"]:
            failed["once"] = True
            raise RuntimeError("fixture rendering failed")
        return queue["phase_report"](analysis, config, folder, phase, **kwargs)
    queue["fake"].write_phase_report = render
    workbench.execute(queue["directory"])
    queue["calls"].clear()
    workbench.execute(queue["directory"])
    assert queue["calls"] == []
    result = read_json(queue["directory"] / "result.json")
    assert "publication_error" not in result["stages"][0]["screening"]


def test_source_change_rejects_resume(queue):
    with queue["source"].open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="frozen input changed"):
        workbench.execute(queue["directory"])


def test_missing_inventory_and_phase_mismatch_cannot_reuse_completion(queue):
    directory = queue["directory"]
    workbench.execute(directory)
    marker = directory / "artifacts/screening/local/completion.json"
    complete = read_json(marker)
    complete["files"] = []
    write_json(marker, complete)
    with pytest.raises(ValueError, match="Required numerical artifacts"):
        workbench.verify_phase(queue["plan"]["stages"][0], marker.parent, queue["plan"], "screening")
    complete["phase"] = "cv"
    write_json(marker, complete)
    with pytest.raises(ValueError, match="phase completion"):
        workbench.verify_phase(queue["plan"]["stages"][0], marker.parent, queue["plan"], "screening")
