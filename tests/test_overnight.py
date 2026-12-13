"""Queue recovery, failure isolation and frozen evidence are operational gates."""
from copy import deepcopy
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from validation_studio import overnight
from validation_studio.demo import create_demo
from validation_studio.engine import default_config
from validation_studio.runtime import digest, read_json, write_json


@pytest.mark.parametrize("logical_cpus,expected", [(1, 1), (64, 63), (128, 127), (300, 256)])
def test_automatic_thread_budget_uses_available_cpus(monkeypatch, logical_cpus, expected):
    monkeypatch.setattr(overnight.os, "sched_getaffinity", lambda pid: set(range(logical_cpus)), raising=False)
    assert overnight.automatic_threads() == expected


@pytest.fixture
def queue(tmp_path, monkeypatch):
    source = tmp_path / "study.csv"
    source.write_text("animal_id,value\n001,1\n")
    base = default_config()
    base["expected_animals"] = 1  # synthetic stub only; real engine is separately tested
    base["models"] = ["xgboost"]
    stages = overnight.fixed_stages(base)[:3]
    for stage in stages:
        stage["config"]["models"] = ["xgboost"]
    plan = {"ok": True, "plan_id": "fixture-plan", "config": base, "stages": stages,
            "source": {"sha256": digest(source), "filename": source.name}, "analysis_identity": overnight.analysis_identity(),
            "assumptions": ["SYNTHETIC fixture, no study claims"], "errors": []}
    directory = tmp_path / "run"
    overnight.initialize_run(directory, source, {"demo": True}, plan)
    calls = []

    def fit(path, config, out, progress=None, resume=False, **kwargs):
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        calls.append(out.name)
        if progress:
            progress({"stage": "features", "message": "Fold 1", "completed": 0, "total": 1})
        evidence = out / "predictions_oof.csv"
        evidence.write_text("animal_id,label,prediction\n001,A,A\n")
        result = {"status": "completed", "summary": {"outer_folds": 1, "input_sha256": digest(source)},
                  "folds": [{"fold": 1}], "partition_isolation": {"new_processing_checks_passed": True},
                  "metrics": {"xgboost": {"pooled": {"accuracy": .8, "macro_f1": .7, "n_windows": 10},
                                           "per_animal": [{"animal_id": "001", "accuracy": .8, "macro_f1": .7}]}},
                  "artifacts": [{"filename": evidence.name, "sha256": digest(evidence)}]}
        write_json(out / "report.json", result)
        return result

    def publish(result, config, out, request, metadata):
        # Publication mutates its own report; this must not invalidate analysis.
        write_json(out / "report.json", {**result, "publication_complete": True})
        (out / "publication.html").write_text("<h1>Synthetic report</h1>")
        return {**result, "publication": {"report_html": "publication.html"}}

    monkeypatch.setattr("validation_studio.engine.run_validation", fit)
    monkeypatch.setattr("validation_studio.worker.publish_single", publish)
    return directory, source, calls, fit, publish


def test_fixed_plan_prioritizes_unchanged_primary_and_limits_design_choices(tmp_path):
    source = tmp_path / "demo.csv"
    create_demo(source)
    plan = overnight.build_plan(source, {"profile": {"recognized": False}}, threads=1)
    assert plan["ok"], plan["errors"]
    assert [s["id"] for s in plan["stages"]] == ["primary", "no-magnetometer", "temporal-15s",
                                                  "temporal-60s", "window-2s", "window-3s"]
    assert plan["workload"]["core_stages"] == 4
    assert plan["workload"]["core_model_fits"] == 1891
    assert plan["workload"]["maximum_model_fits"] == 2745
    assert plan["workload"]["stages"] == 6
    assert [s["priority"] for s in plan["stages"]] == list(range(1, 7))
    assert all(s["config"]["features"]["include_vedba"] for s in plan["stages"])
    assert not plan["stages"][1]["config"]["features"]["include_magnetometer"]
    assert all(s["config"]["features"]["window_seconds"] >= 1 for s in plan["stages"])
    assert plan["config"]["features"]["window_seconds"] == 1
    assert plan["config"]["other_policy"] == "exclude"
    assert plan["config"]["models"] == ["xgboost", "random_forest"]
    for stage in plan["stages"]:
        assert stage["config"]["tuning"]["trials"] == 20
        assert stage["config"]["validation"]["inner_splits"] == 3
        assert not stage["config"]["deployment"]["fit_final"]
        assert stage["config"]["features"]["target_hz"] == 10
    assert any("no acquisition-rate experiment" in note.lower() for note in plan["assumptions"])


def test_profile_cannot_sneak_in_exploratory_design_choices():
    profile = {"recognized": True, "config": {"other_policy": "keep", "models": ["random_forest"],
        "features": {"window_seconds": 99}, "tuning": {"trials": 1}, "timestamp_policy": "uniform_within_second"}}
    config = overnight.fixed_config(profile, threads=1)
    assert config["timestamp_policy"] == "uniform_within_second"
    assert config["features"]["window_seconds"] == 1
    assert config["tuning"]["trials"] == 20
    assert config["other_policy"] == "exclude"


def test_failure_is_visible_but_does_not_stop_later_stages(queue, monkeypatch):
    directory, _, calls, fit, _ = queue
    def fail_middle(path, config, out, **kwargs):
        if Path(out).name == "no-magnetometer":
            raise RuntimeError("Synthetic out-of-memory failure")
        return fit(path, config, out, **kwargs)
    monkeypatch.setattr("validation_studio.engine.run_validation", fail_middle)
    assert overnight.execute(directory) == 2
    result = read_json(directory / "result.json")
    assert [s["status"] for s in result["stages"]] == ["completed", "failed", "completed"]
    assert result["status"] == "needs_attention"
    assert calls == ["primary", "no-vedba"]
    assert "out-of-memory" in result["stages"][1]["error"]
    assert (directory / "artifacts/revision/README_FIRST.md").is_file()


def test_pause_and_resume_reuses_completed_stages(queue, monkeypatch):
    directory, _, calls, _, publish = queue
    def pause_after_primary(result, config, out, *args):
        value = publish(result, config, out, *args)
        if out.name == "primary":
            (directory / "pause.requested").touch()
        return value
    monkeypatch.setattr("validation_studio.worker.publish_single", pause_after_primary)
    assert overnight.execute(directory) == 2
    assert read_json(directory / "status.json")["status"] == "paused"
    assert calls == ["primary"]
    assert (directory / "artifacts/revision/index.html").exists()
    (directory / "pause.requested").unlink()
    monkeypatch.setattr("validation_studio.worker.publish_single", publish)
    assert overnight.execute(directory) == 0
    assert calls == ["primary", "no-magnetometer", "no-vedba"]
    assert read_json(directory / "result.json")["stages"][0]["reused"]


def test_report_failure_retries_without_refitting_and_mutable_reports_do_not_break_integrity(queue, monkeypatch):
    directory, _, calls, _, publish = queue
    def fail_report(result, config, out, *args):
        write_json(out / "report.json", {"unfinished_render": True})
        raise RuntimeError("Synthetic renderer error")
    monkeypatch.setattr("validation_studio.worker.publish_single", fail_report)
    assert overnight.execute(directory) == 2
    assert len(calls) == 3
    monkeypatch.setattr("validation_studio.worker.publish_single", publish)
    assert overnight.execute(directory) == 0
    assert len(calls) == 3
    assert all(not s.get("publication_error") for s in read_json(directory / "result.json")["stages"])


def test_corrupt_primary_is_withheld_and_never_silently_refitted(queue):
    directory, _, calls, _, _ = queue
    assert overnight.execute(directory) == 0
    evidence = directory / "artifacts/stages/primary/predictions_oof.csv"
    evidence.write_text("CORRUPTED")
    assert overnight.execute(directory) == 2
    result = read_json(directory / "result.json")
    assert result["stages"][0]["status"] == "failed"
    assert result["stages"][0]["verified"] is False
    assert not result["revision_packet"]["primary_verified"]
    assert "result" not in result["stages"][0]
    assert evidence.read_text() == "CORRUPTED"
    assert len(calls) == 3


def test_data_or_saved_design_changes_refuse_resume_before_fitting(queue):
    directory, source, calls, _, _ = queue
    before = source.read_bytes()
    source.write_text("different data")
    with pytest.raises(ValueError, match="CSV changed"):
        overnight.execute(directory)
    source.write_bytes(before)
    assert overnight.execute(directory) == 0
    result = read_json(directory / "result.json")
    result["stages"][0]["config"]["features"]["window_seconds"] = 2
    write_json(directory / "result.json", result)
    with pytest.raises(ValueError, match="frozen plan"):
        overnight.execute(directory)
    assert len(calls) == 3


def test_output_lock_refuses_concurrent_writer_without_pid_signals(queue):
    directory, _, _, _, _ = queue
    with overnight.run_lock(directory):
        with pytest.raises(ValueError, match="Another validation process"):
            with overnight.run_lock(directory):
                pass
    with overnight.run_lock(directory):
        pass


@pytest.fixture
def legacy_queue(queue, monkeypatch):
    """A failed final 0.1-second stage with eight complete synthetic analyses."""
    directory, source, calls, fit, publish = queue
    directory = directory.rename(directory.with_name("a" * 32))
    request = read_json(directory / "request.json")
    plan = request["plan"]
    request["config"].update(expected_animals=7, timestamp_policy="uniform_within_second")
    plan["config"] = deepcopy(request["config"])
    plan["audit_summary"] = {"modelled_classes": ["Foraging", "Resting", "Running", "Sleeping", "Trotting", "Vigilance", "Walking"]}
    stages = overnight.fixed_stages(request["config"])
    last = deepcopy(stages[-1])
    config = deepcopy(request["config"])
    config["models"] = ["xgboost"]
    config["importance"]["enabled"] = False
    config["features"].update(window_seconds=.1, stride_seconds=.1)
    last.update(id="window-0p1s", label="0.1-second output intervals", priority=9,
                config=config, artifacts_path="stages/window-0p1s")
    plan["stages"] = [*stages, last]
    write_json(directory / "request.json", request)
    write_json(directory / "artifacts/overnight_plan.json", plan)

    def legacy_fit(path, config, out, **kwargs):
        if Path(out).name == "window-0p1s":
            raise PermissionError("[WinError 5] Access denied replacing status.json")
        value = fit(path, config, out, **kwargs)
        count = (config["expected_animals"] if config["validation"]["strategy"] == "leave_one_animal_out"
                 else config["validation"]["n_splits"])
        value["summary"]["outer_folds"] = count
        value["folds"] = [{"fold": i} for i in range(1, count + 1)]
        return value

    monkeypatch.setattr("validation_studio.engine.run_validation", legacy_fit)
    assert overnight.execute(directory) == 2
    assert calls == list(overnight.RETAINED_STAGE_IDS)
    # Reproduce a software update: ordinary numerical resume must still refuse.
    request = read_json(directory / "request.json")
    request["plan"]["analysis_identity"]["source"]["engine.py"] = "recorded-old-numerical-source"
    write_json(directory / "request.json", request)
    write_json(directory / "artifacts/overnight_plan.json", request["plan"])
    return directory, source, calls, publish


def test_legacy_final_stage_withdrawal_finishes_reports_without_refitting(legacy_queue, monkeypatch):
    directory, _, calls, _ = legacy_queue
    original_request = (directory / "request.json").read_bytes()
    original_plan = (directory / "artifacts/overnight_plan.json").read_bytes()
    historical = directory / "artifacts/stages/window-0p1s/partial-evidence.txt"
    historical.parent.mkdir(parents=True, exist_ok=True)
    historical.write_text("Keep unfinished historical evidence")
    with pytest.raises(ValueError, match="code or numerical software changed"):
        overnight.execute(directory)
    def forbidden(*args, **kwargs):
        raise AssertionError("Report-only withdrawal must never fit a model")
    monkeypatch.setattr("validation_studio.engine.run_validation", forbidden)
    info = overnight.ten_hz_retirement_info(directory)
    assert info["available"] and info["eligible"] and not info["already_withdrawn"]
    assert overnight.finalize_without_10hz(directory) == 0
    result, state = read_json(directory / "result.json"), read_json(directory / "status.json")
    assert result["status"] == state["status"] == "completed"
    assert state["stages_completed"] == state["stages_total"] == 8
    assert state["stages_withdrawn"] == 1
    assert result["stages"][-1]["status"] == "withdrawn"
    assert "error" not in result["stages"][-1]
    assert "WinError 5" in result["scope_amendment"]["previous_stage"]["error"]
    assert result["scope_amendment"]["analysis_refitted"] is False
    assert overnight.valid_scope_amendment(result, read_json(directory / "request.json")["plan"])
    assert (directory / "request.json").read_bytes() == original_request
    assert (directory / "artifacts/overnight_plan.json").read_bytes() == original_plan
    assert historical.read_text() == "Keep unfinished historical evidence"
    assert calls == list(overnight.RETAINED_STAGE_IDS)
    assert overnight.ten_hz_retirement_info(directory)["already_withdrawn"]
    assert overnight.finalize_without_10hz(directory) == 0
    assert (directory / "request.json").read_bytes() == original_request
    assert (directory / "artifacts/scope_amendment.json").is_file()
    assert "Campaign state: completed" in (directory / "artifacts/revision/index.html").read_text()


@pytest.mark.parametrize("damage", ["data", "evidence", "manifest", "folds", "plan", "stage_design"])
def test_legacy_withdrawal_refuses_incomplete_or_changed_evidence(legacy_queue, damage):
    directory, source, calls, _ = legacy_queue
    folder = directory / "artifacts/stages/primary"
    if damage == "data":
        source.write_text("different input")
    elif damage == "evidence":
        (folder / "predictions_oof.csv").write_text("changed predictions")
    elif damage == "manifest":
        (folder / "completion.json").unlink()
    elif damage == "folds":
        analysis = read_json(folder / "analysis_result.json")
        analysis["folds"] = []
        write_json(folder / "analysis_result.json", analysis)
        completion = read_json(folder / "completion.json")
        for item in completion["files"]:
            if item["path"] == "analysis_result.json":
                item["sha256"] = digest(folder / "analysis_result.json")
        write_json(folder / "completion.json", completion)
    elif damage == "plan":
        plan = read_json(directory / "artifacts/overnight_plan.json")
        plan["assumptions"] = ["changed original plan"]
        write_json(directory / "artifacts/overnight_plan.json", plan)
    else:
        result = read_json(directory / "result.json")
        result["stages"][0]["config"]["features"]["window_seconds"] = 2
        write_json(directory / "result.json", result)
    before = (directory / "result.json").read_bytes()
    with pytest.raises(ValueError):
        overnight.finalize_without_10hz(directory)
    assert (directory / "result.json").read_bytes() == before
    assert calls == list(overnight.RETAINED_STAGE_IDS)


def test_legacy_withdrawal_report_retry_is_independent_of_numerical_source(legacy_queue, monkeypatch):
    directory, _, calls, publish = legacy_queue
    report = directory / "artifacts/stages/primary/publication.html"
    report.unlink()
    def fail_publish(*args, **kwargs):
        raise RuntimeError("report renderer unavailable")
    monkeypatch.setattr("validation_studio.worker.publish_single", fail_publish)
    assert overnight.finalize_without_10hz(directory) == 2
    result = read_json(directory / "result.json")
    assert result["status"] == "needs_attention"
    assert result["stages"][0]["publication_error"] == "report renderer unavailable"
    monkeypatch.setattr("validation_studio.worker.publish_single", publish)
    assert overnight.finalize_without_10hz(directory) == 0
    assert report.is_file()
    assert calls == list(overnight.RETAINED_STAGE_IDS)


def _retained_predictions(directory):
    """Small matched predictions for real report-only comparison callbacks."""
    import pandas as pd
    for identifier in overnight.RETAINED_STAGE_IDS:
        folder = directory / "artifacts/stages" / identifier
        predictions = folder / "predictions_oof.csv"
        pd.DataFrame({"animal_id": ["001", "001", "002", "002"],
                      "session_id": ["s1", "s1", "s2", "s2"],
                      "raw_start_row": [0, 10, 20, 30], "raw_end_row": [9, 19, 29, 39],
                      "label": ["A", "B", "B", "A"], "prediction": ["A", "A", "B", "A"],
                      "model": ["xgboost"] * 4}).to_csv(predictions, index=False)
        completion = read_json(folder / "completion.json")
        for item in completion["files"]:
            if item["path"] == "predictions_oof.csv":
                item["sha256"] = digest(predictions)
        write_json(folder / "completion.json", completion)


def test_recovery_reports_real_phases_before_package_completion(legacy_queue, monkeypatch):
    directory, _, calls, _ = legacy_queue
    _retained_predictions(directory)
    updates = []
    original_write = overnight.write_json

    def record(path, value):
        if path == directory / "status.json":
            updates.append(deepcopy(value))
        original_write(path, value)

    monkeypatch.setattr(overnight, "write_json", record)
    assert overnight.finalize_without_10hz(directory) == 0
    phases = [item["progress"]["stage"] for item in updates]
    assert all(phase in phases for phase in ("verifying", "reporting", "sensor_comparisons", "revision_packet", "completed"))
    assert phases.index("sensor_comparisons") < phases.index("revision_packet") < phases.index("completed")
    assert all(item["status"] == "running" for item in updates[:-1])
    assert any("bootstrap 0 / 1000" in item["progress"]["message"] for item in updates)
    comparisons = read_json(directory / "artifacts/sensor_comparisons.json")
    assert len(comparisons) == 3 and all(item["status"] == "completed" for item in comparisons)
    assert calls == list(overnight.RETAINED_STAGE_IDS)


@pytest.mark.parametrize("flag,expected", [("pause.requested", "paused"), ("cancel.requested", "cancelled")])
def test_recovery_obeys_requests_during_sensor_bootstrap_and_resumes_without_refit(legacy_queue, monkeypatch, flag, expected):
    from validation_studio import multitemporal
    directory, _, calls, _ = legacy_queue
    _retained_predictions(directory)
    original_request = (directory / "request.json").read_bytes()
    original_plan = (directory / "artifacts/overnight_plan.json").read_bytes()
    child = directory.parent / ("b" * 32)
    multitemporal.initialize_run(child, directory)
    original_write = overnight.write_json
    requested = False

    def request_during_bootstrap(path, value):
        nonlocal requested
        original_write(path, value)
        if path == directory / "status.json" and not requested and "bootstrap 0 /" in value.get("progress", {}).get("message", ""):
            requested = True
            (directory / flag).touch()

    monkeypatch.setattr(overnight, "write_json", request_during_bootstrap)
    assert overnight.finalize_without_10hz(directory) == 2
    assert requested
    state = read_json(directory / "status.json")
    result = read_json(directory / "result.json")
    assert state["status"] == result["status"] == expected
    assert state["operation"] == "finish_without_10hz"
    assert "completed_at" not in result["scope_amendment"]
    assert not multitemporal.dependency_state(child)["ready"]
    assert all(stage["status"] == "completed" for stage in result["stages"][:-1])
    (directory / flag).unlink()
    assert overnight.finalize_without_10hz(directory) == 0
    assert multitemporal.dependency_state(child)["ready"]
    assert (directory / "request.json").read_bytes() == original_request
    assert (directory / "artifacts/overnight_plan.json").read_bytes() == original_plan
    assert calls == list(overnight.RETAINED_STAGE_IDS)


def test_pause_during_initial_verification_preserves_unamended_evidence(legacy_queue, monkeypatch):
    directory, _, calls, _ = legacy_queue
    before = (directory / "result.json").read_bytes()
    original_write = overnight.write_json

    def request_before_hash(path, value):
        original_write(path, value)
        if path == directory / "status.json" and value.get("progress", {}).get("stage") == "verifying":
            (directory / "pause.requested").touch()

    monkeypatch.setattr(overnight, "write_json", request_before_hash)
    assert overnight.finalize_without_10hz(directory) == 2
    assert read_json(directory / "status.json")["status"] == "paused"
    assert (directory / "result.json").read_bytes() == before
    assert calls == list(overnight.RETAINED_STAGE_IDS)


def test_retirement_ui_preflight_is_cheap_and_cannot_authorize_arbitrary_skips(legacy_queue, monkeypatch):
    directory, _, _, _ = legacy_queue
    def no_hash(*args):
        raise AssertionError("UI polling must not hash source or stage files")
    monkeypatch.setattr(overnight, "digest", no_hash)
    assert overnight.ten_hz_retirement_info(directory)["eligible"]
    (directory / "artifacts/stages/axes-only/completion.json").unlink()
    info = overnight.ten_hz_retirement_info(directory)
    assert info["available"] and not info["eligible"]
    assert info["missing_stage_ids"] == ["axes-only"]
    result = read_json(directory / "result.json")
    result["stages"][0]["status"] = "withdrawn"
    result["stages"][-1]["status"] = "withdrawn"
    assert not overnight.valid_scope_amendment(result, read_json(directory / "request.json")["plan"])


@pytest.mark.parametrize("design", [overnight.fixed_stages, overnight.current_stages])
def test_six_and_eight_stage_plans_cannot_use_legacy_withdrawal(queue, design):
    directory, _, _, _, _ = queue
    request = read_json(directory / "request.json")
    request["plan"]["stages"] = design(request["config"])
    write_json(directory / "request.json", request)
    assert not overnight.ten_hz_retirement_info(directory)["available"]
    with pytest.raises(ValueError, match="nine-stage"):
        overnight.finalize_without_10hz(directory)


def test_waiting_multitemporal_child_releases_after_actual_retirement_finalizer(legacy_queue):
    from validation_studio import multitemporal
    directory, _, calls, _ = legacy_queue
    child = directory.parent / ("b" * 32)
    multitemporal.initialize_run(child, directory)
    waiting = multitemporal.dependency_state(child)
    assert not waiting["ready"] and waiting["status"] == "waiting"
    assert overnight.finalize_without_10hz(directory) == 0
    released = multitemporal.dependency_state(child)
    assert released["ready"] and released["status"] == "queued"
    assert calls == list(overnight.RETAINED_STAGE_IDS)


def test_withdrawal_dependency_still_requires_complete_verified_reports(legacy_queue):
    from validation_studio import multitemporal
    directory, _, _, _ = legacy_queue
    child = directory.parent / ("b" * 32)
    multitemporal.initialize_run(child, directory)
    assert overnight.finalize_without_10hz(directory) == 0
    original = read_json(directory / "result.json")
    for damage in ("packet", "publication", "amendment", "unverified", "retained_withdrawal", "incomplete_scope"):
        result = deepcopy(original)
        if damage == "packet":
            result.pop("revision_packet")
        elif damage == "publication":
            result["stages"][0]["publication_error"] = "report missing"
        elif damage == "amendment":
            result["scope_amendment"]["retired_stage_id"] = "primary"
        elif damage == "unverified":
            result["stages"][0]["verified"] = False
        elif damage == "retained_withdrawal":
            result["stages"][0]["status"] = "withdrawn"
        else:
            result["scope_amendment"].pop("completed_at")
        write_json(directory / "result.json", result)
        dependency = multitemporal.dependency_state(child)
        assert not dependency["ready"], damage
    write_json(directory / "result.json", original)
    assert multitemporal.dependency_state(child)["ready"]


def test_real_xgboost_rf_queue_resumes_fold_and_builds_publication(tmp_path, monkeypatch):
    import numpy as np
    import pandas as pd
    from validation_studio import engine
    rows, rng = [], np.random.default_rng(42)
    for animal in ["001", "NA", "deer C"]:
        for sample in range(80):
            row = {"animal_id": animal, "timestamp": str(pd.Timestamp("2024-01-01") + pd.Timedelta(seconds=sample / 10)),
                   "label": "Resting" if sample < 40 else "Foraging"}
            for i, channel in enumerate(["acc_x", "acc_y", "acc_z", "mag_x", "mag_y", "mag_z"]):
                row[channel] = rng.normal(i + (sample >= 40), .05)
            rows.append(row)
    source = tmp_path / "actual_synthetic.csv"
    pd.DataFrame(rows).to_csv(source, index=False)
    config = engine.default_config()
    config.update(expected_animals=3, input_stage="raw")
    config["tuning"].update(trials=1, threads=1)
    config["validation"]["inner_splits"] = 2
    config["uncertainty"]["bootstrap_repeats"] = 3
    config = engine.audit_dataset(source, config)["config"]
    plan = {"ok": True, "plan_id": "actual-synthetic", "config": config,
            "stages": overnight.fixed_stages(config)[:1], "source": {"sha256": digest(source)},
            "analysis_identity": overnight.analysis_identity(), "assumptions": ["SYNTHETIC integration test"]}
    directory = tmp_path / "actual_run"
    overnight.initialize_run(directory, source, {"demo": True}, plan)
    def tiny_parameters(trial, model):
        return {"n_estimators": trial.suggest_int("n_estimators", 3, 3), "max_depth": trial.suggest_int("max_depth", 2, 2)}
    monkeypatch.setattr(engine, "_suggest_params", tiny_parameters)
    original = engine.run_validation
    def interrupted(path, config, out, *, progress, **kwargs):
        def observed(update):
            if update.get("stage") == "fold_checkpoint" and update.get("fold") == 1:
                (directory / "pause.requested").touch()
            progress(update)
        return original(path, config, out, progress=observed, **kwargs)
    monkeypatch.setattr(engine, "run_validation", interrupted)
    assert overnight.execute(directory) == 2
    assert read_json(directory / "status.json")["status"] == "paused"
    assert not read_json(directory / "result.json")["revision_packet"]["primary_verified"]
    (directory / "pause.requested").unlink()
    monkeypatch.setattr(engine, "run_validation", original)
    assert overnight.execute(directory) == 0
    result = read_json(directory / "result.json")
    assert result["stages"][0]["result"]["resume"]["reused_folds"] == [1]
    assert result["revision_packet"]["primary_verified"]
    report = directory / "artifacts" / result["stages"][0]["report_html"]
    assert "SYNTHETIC DEMONSTRATION" in report.read_text()
    assert (directory / "artifacts/revision/primary_per_class.csv").is_file()


@pytest.mark.parametrize("value", [True, 0, -1, float("nan"), float("inf"), 169, "12"])
def test_invalid_budget_cannot_launch(value):
    with pytest.raises(ValueError):
        overnight.checked_hours(value)


def test_sensor_effect_requires_identical_heldout_support(tmp_path):
    import pandas as pd
    config = default_config()
    config["uncertainty"]["bootstrap_repeats"] = 3
    stages = overnight.fixed_stages(config)[:3]
    result = {"stages": stages}
    for stage in stages:
        stage.update(status="completed", verified=True, result={"folds": [
            {"fold": 1, "train_row_hash": "training", "test_row_hash": "testing"}]})
        folder = tmp_path / stage["artifacts_path"]
        folder.mkdir(parents=True)
        table = pd.DataFrame({"animal_id": ["001", "NA"], "session_id": ["s", "s"],
            "raw_start_row": [0, 1], "raw_end_row": [0, 1], "label": ["A", "B"],
            "prediction": ["A", "B"] if stage["id"] == "primary" else ["B", "B"], "model": ["xgboost", "xgboost"]})
        if stage["id"] == "no-vedba":
            table.loc[0, "raw_start_row"] = 99
        table.to_csv(folder / "predictions_oof.csv", index=False)
    overnight.update_sensor_comparisons(result, tmp_path)
    comparisons = {item["stage_id"]: item for item in result["sensor_comparisons"]}
    assert comparisons["no-magnetometer"]["status"] == "completed"
    assert comparisons["no-magnetometer"]["comparison"]["pooled_difference"]["accuracy"] == -.5
    assert {a["animal_id"] for a in comparisons["no-magnetometer"]["comparison"]["per_animal"]} == {"001", "NA"}
    assert comparisons["no-vedba"]["status"] == "unavailable"
    assert "comparison" not in comparisons["no-vedba"]


def test_browser_start_deduplicates_and_queue_waits_for_active_job(tmp_path, monkeypatch):
    from validation_studio.server import create_app
    root = tmp_path / "workspace"
    live = []
    class Process:
        def __init__(self, *args, **kwargs):
            self.returncode = None
            live.append(self)
        def poll(self):
            return self.returncode
        def wait(self, timeout=None):
            self.returncode = 0
            return 0
        def terminate(self):
            self.returncode = 0
        def kill(self):
            self.returncode = -9
    monkeypatch.setattr("validation_studio.server.subprocess.Popen", Process)
    with TestClient(create_app(root), base_url="http://127.0.0.1") as client:
        client.headers["X-Studio-Token"] = client.get("/api/bootstrap").json()["session_token"]
        first = client.post("/api/demo").json()
        endpoint = f"/api/datasets/{first['id']}/overnight-plan"
        plan = client.post(endpoint, json={}).json()
        assert plan["ok"]
        payload = {"dataset_id": first["id"], "hours": 12}
        started = client.post("/api/overnight/start", json=payload)
        assert started.status_code == 200, started.text
        duplicate = client.post("/api/overnight/start", json=payload)
        assert duplicate.json()["id"] == started.json()["id"]
        assert len(live) == 1
        paused = client.post(f"/api/runs/{started.json()['id']}/pause", json={})
        assert paused.json()["status"] == "pausing"
        # A different input creates another plan but is queued, never concurrent.
        second = client.post("/api/demo").json()
        source = root / "datasets" / second["id"] / "input.csv"
        source.write_text(source.read_text() + "\n")
        queued = client.post("/api/overnight/start", json={"dataset_id": second["id"], "hours": 12})
        assert queued.status_code == 200, queued.text
        assert queued.json()["status"] == "queued"
        assert len(live) == 1
        assert client.get("/api/overnight").json()["active_run"]

