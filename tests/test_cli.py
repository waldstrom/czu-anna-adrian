"""Headless preflight must not fit models or overwrite recorded analyses."""
import json

import pytest

from validation_studio.demo import create_demo
from validation_studio.engine import default_config
from validation_studio.run import main


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    source = tmp_path / "sensor.csv"
    create_demo(source)
    config = default_config()
    config["input_stage"] = "raw"
    config["models"] = ["random_forest"]
    config["tuning"]["trials"] = 1
    config["validation"].update(strategy="stratified_group", n_splits=2, inner_splits=2)
    settings = tmp_path / "config.json"
    settings.write_text(json.dumps(config))
    plan = {"temporal_windows": [1, 2], "acquisition_hz": [], "feature_sets": [],
            "pose_addition": False, "other_policies": [], "temporal_holdout": False}
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(json.dumps(plan))
    def no_worker(*args, **kwargs):
        raise AssertionError("A preflight or rejected command must not start model fitting")
    monkeypatch.setattr("validation_studio.worker.execute", no_worker)
    args = ["--data", str(source), "--config", str(settings), "--campaign", str(plan_file),
            "--output", str(tmp_path / "result"), "--plan-only"]
    return tmp_path, args


def test_preflight_can_be_refreshed_without_starting_a_run(prepared):
    root, args = prepared
    assert main(args) == 0
    planned = json.loads((root / "result" / "planned_comparisons.json").read_text())
    assert planned["can_run"] and planned["workload"]["runs"] == 2
    assert not (root / "result" / "request.json").exists()
    assert main(args) == 0


def test_missing_campaign_cannot_silently_become_a_single_run(prepared):
    root, args = prepared
    args[args.index("--campaign") + 1] = str(root / "absent.json")
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2
    assert not (root / "result").exists()


def test_saved_analysis_is_protected_from_preflight_overwrite(prepared):
    root, args = prepared
    result = root / "result"
    result.mkdir()
    record = result / "analysis_result.json"
    record.write_text('{"status":"completed","marker":"retain"}')
    before = record.read_bytes()
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2
    assert record.read_bytes() == before
