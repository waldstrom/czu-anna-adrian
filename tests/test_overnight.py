"""Queue recovery, failure isolation and frozen evidence are operational gates."""
from copy import deepcopy
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from validation_studio import overnight
from validation_studio.demo import create_demo
from validation_studio.engine import default_config
from validation_studio.runtime import digest, read_json, write_json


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
    assert [s["id"] for s in plan["stages"][:5]] == ["primary", "no-magnetometer", "no-vedba", "temporal-15s", "temporal-60s"]
    assert plan["workload"]["core_stages"] == 5
    assert plan["workload"]["core_model_fits"] == 2318
    assert plan["workload"]["maximum_model_fits"] == 4026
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

