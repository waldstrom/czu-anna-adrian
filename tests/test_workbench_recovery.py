"""Regression for Windows CV manifests and older, fully computed phases."""
from copy import deepcopy

from fastapi.testclient import TestClient
import pytest

from validation_studio import engine, workbench, worker
from validation_studio.overnight import fingerprint
from validation_studio.runtime import digest, read_json, write_json
from validation_studio.server import create_app
from test_workbench import source


def test_windows_cv_recovery_does_not_resume_numerical_work(source, tmp_path, monkeypatch):
    path, dataset = source
    root = tmp_path / "workspace"
    directory = root / "runs" / ("b" * 32)
    plan = workbench.build_plan(path, dataset, options={
        "experiment_ids": ["local"], "trials": 1, "inner_splits": 2, "threads": 1})
    stage = plan["stages"][0]
    config = stage["config"]
    config["importance"]["enabled"] = False
    config["deployment"]["fit_final"] = False
    config["uncertainty"]["bootstrap_repeats"] = 3
    plan["analysis_identity"]["source"]["workbench.py"] = "0" * 64
    plan.pop("plan_id")
    plan["plan_id"] = fingerprint(plan)
    status = workbench.initialize_run(directory, path, dataset, plan)
    folder = directory / "artifacts" / stage["cv"]["artifacts_path"]
    monkeypatch.setattr(engine, "_suggest_params", lambda trial, name, *args: {
        "n_estimators": trial.suggest_int("n_estimators", 3, 3), "max_depth": 2})
    analysis = engine.run_validation(path, config, folder)
    assert len(analysis["folds"]) == 7
    assert all("\\" not in item["filename"] for item in analysis["artifacts"])
    for item in analysis["artifacts"]:
        item["filename"] = item["filename"].replace("/", "\\")
    write_json(folder / "analysis_result.json", analysis)
    before = digest(folder / "analysis_result.json")
    stages = deepcopy(plan["stages"])
    stages[0]["screening"].update(status="skipped")
    stages[0]["cv"].update(status="failed", completed_folds=7,
        error="ValueError: Numerical phase finished without its required auditable artifacts.")
    write_json(directory / "result.json", {"kind": "workbench", "plan_id": plan["plan_id"],
        "source": plan["source"], "config": plan["config"], "stages": stages, "status": "needs_attention",
        "screening": plan["screening"], "assumptions": plan["assumptions"], "comparison_specs": []})
    status.update(status="needs_attention")
    write_json(directory / "status.json", status)

    with pytest.raises(ValueError, match="Numerical code"):
        workbench.verify_request(directory)
    monkeypatch.setattr(engine, "_fit", lambda *a, **k: pytest.fail("No numerical fitting on recovery"))
    monkeypatch.setattr(worker, "publish_single", lambda *a, **k: {"publication": {"report_html": "publication.html"}})
    route = f"/api/runs/{directory.name}"
    with TestClient(create_app(root), base_url="http://127.0.0.1") as client:
        client.headers["X-Studio-Token"] = client.get("/api/bootstrap").json()["session_token"]
        saved = client.get(route).json()
        assert not saved["compatibility"]["compatible"]
        assert saved["recoverable_cv"] == ["local"]
        recover = lambda: client.post(route + "/workbench-recover", json={"stage_id": "local"})
        for relative in ["models/xgboost_fold_07.joblib", "predictions_oof.csv",
                         ".checkpoints/fold_01/state.json", "split_manifest.csv"]:
            asset = folder / relative
            data = asset.read_bytes()
            asset.write_bytes(data + b"\nBAD")
            assert recover().status_code == 409
            assert not (folder / "completion.json").exists()
            assert digest(folder / "analysis_result.json") == before
            asset.write_bytes(data)
        response = recover()
        assert response.status_code == 200, response.text[:500]
        restored = response.json()
        assert restored["status"] == "completed"
        assert restored["recoverable_cv"] == []
        assert restored["cv_completed"] == 1
        assert not restored["compatibility"]["compatible"]
        record = restored["result"]["stages"][0]["cv"]
        assert record["verified"] and record["status"] == "completed"
        assert record["recovery"]["new_fits"] == 0
        assert (directory / "artifacts" / record["report_html"]).is_file()
        assert digest(folder / "analysis_result.json") == before
        assert workbench.verify_phase(stage, folder, plan, "cv") == analysis
        assert recover().status_code == 409


def test_deployment_files_required_only_for_final_fit():
    stage = {"config": {"deployment": {"fit_final": True}, "models": ["xgboost", "random_forest"]}}
    extra = {"inference_bundle.zip", "deployment_fits.json",
             "models/xgboost_final.joblib", "models/random_forest_final.joblib"}
    assert extra <= workbench._required_phase_files(stage, "cv")
    assert not extra & workbench._required_phase_files(stage, "screening")
    stage["config"]["deployment"]["fit_final"] = False
    assert not extra & workbench._required_phase_files(stage, "cv")


@pytest.mark.parametrize("name", ["..\\models\\escaped", "C:\\escaped", "/abs", "models//foo"])
def test_portable_manifest_rejects_non_relative_paths(tmp_path, name):
    with pytest.raises(ValueError, match="artifact path"):
        workbench._phase_inventory({}, tmp_path, "cv", {"artifacts": [{"filename": name, "sha256": "x"}]})
