"""Round-trip each final model through an isolated, unpacked inference package."""
import json
import os
import subprocess
import sys
import zipfile

import joblib
import numpy as np
import pandas as pd
import pytest

from validation_studio import engine
from validation_studio.runtime import digest


@pytest.mark.parametrize("pooling,model", [("off", "xgboost"), ("locomotion", "random_forest")])
def test_independent_final_fits_and_offline_predictions(tmp_path, monkeypatch, pooling, model):
    pytest.importorskip("optuna")
    if model == "xgboost":
        pytest.importorskip("xgboost")
    labels = ["0", "Foraging", "Resting", "Running", "Sleeping", "Trotting", "Vigilance", "Walking"]
    t = np.arange(240)
    raw = pd.concat([pd.DataFrame({
        "animal": f"DT{i}", "session": "r1", "label": np.array(labels)[t // 30], "date": "2024-08-15",
        "timestamp": pd.date_range("2024-08-15T12:00:00.500Z", periods=len(t), freq="100ms"),
        "ax": np.sin(t/3)+i, "ay": np.cos(t/4), "az": 1., "VeDBA": "ignored",
        "mx": np.sin(t/7), "my": np.cos(t/8), "mz": 5.}) for i in range(3)])
    source = tmp_path / "training.csv"
    raw.to_csv(source, index=False)
    config = engine.default_config()
    config.update(expected_animals=3, models=[model], input_stage="raw",
                  timestamp_policy="exact_elapsed", unlabelled_policy="context_only",
                  label_pooling=pooling)
    config["features"].update(multitemporal="context_v1", motion="motion_v1")
    if pooling == "locomotion":
        config["features"].update(include_magnetometer=False, relative_posture=True,
                                  raw_gait=True, context_max_seconds=10)
    config["deployment"]["fit_final"] = True
    config["validation"]["inner_splits"] = 2
    config["tuning"].update(threads=1, trials=1)
    config["uncertainty"]["bootstrap_repeats"] = 0
    monkeypatch.setattr(engine, "_suggest_params", lambda trial, name: {
        "n_estimators": trial.suggest_int("n_estimators", 4, 4),
        "max_depth": trial.suggest_int("max_depth", 2, 2)})
    out = tmp_path / "cv"
    result = engine.run_validation(source, config, out)
    final = result["deployment_fits"][0]
    assert len(result["folds"]) == 3 and final["training_windows"] == 3 * 21
    info = result["inference"]
    assert len(info["classes"]) == (7 if pooling == "off" else 6)
    assert ("Fast locomotion" in info["classes"]) == (pooling == "locomotion")
    assert info["models"] == [model]
    assert digest(out / info["archive"]) == info["sha256"]
    assert info["archive"] in {a["filename"] for a in result["artifacts"]}
    unpacked = tmp_path / "inference"
    with zipfile.ZipFile(out / info["archive"]) as archive:
        assert not any("fold_" in p or "excerpt" in p or "training.csv" in p for p in archive.namelist())
        archive.extractall(unpacked)
    manifest = json.loads((unpacked / "manifest.json").read_text())
    assert manifest["input_sha256"] == digest(source)
    assert "supplied_vedba" not in manifest["required_columns"]
    assert manifest["effective_sensors"]["include_vedba"]
    assert manifest["classes"] == info["classes"]
    assert final["feature_order"] == joblib.load(unpacked / final["asset"])["feature_names"]
    assert "vedba__mean" in final["feature_order"]
    # Run the copy shipped with the model, without imports from the repository.
    test = tmp_path / "unlabelled.csv"
    new_data = raw.iloc[:240].drop(columns=["label", "VeDBA", "date"])
    if pooling == "locomotion":
        assert not any(key.startswith("mag_") for key in manifest["required_columns"])
        assert any(key.startswith("posture_") for key in final["feature_order"])
        assert any(key.startswith("gait_") for key in final["feature_order"])
        new_data = new_data.drop(columns=["mx", "my", "mz"])
    new_data.to_csv(test, index=False)
    reference = engine.predict_csv(test, out / final["asset"])
    new_data.rename(columns={"ax": "forward"}).to_csv(test, index=False)
    (unpacked / "mapping.json").write_text('{"acc_x": "forward"}')
    def run_cli(name):
        return subprocess.run([sys.executable, "predict.py", model, str(test), name, "--columns", "mapping.json"],
            cwd=unpacked, env={**os.environ, "PYTHONPATH": ""}, capture_output=True, text=True)
    command = run_cli("out.csv")
    assert command.returncode == 0, command.stderr
    output = pd.read_csv(unpacked / "out.csv")
    assert len(output) == 24 and not {"label", "original_label", "bout_ids"} & set(output)
    assert list(output["prediction"]) == list(reference["prediction"])
    np.testing.assert_allclose(output.filter(regex="^probability_"), reference.filter(regex="^probability_"))
    metadata = json.loads((unpacked / "out.csv.metadata.json").read_text())
    assert list(metadata["probability_columns"].values()) == info["classes"]
    assert metadata["training_input_sha256"] == digest(source)
    assert metadata["inference_input_sha256"] == digest(test)
    assert metadata["model_sha256"] == digest(unpacked / final["asset"])
    (unpacked / final["asset"]).write_bytes(b"tampered")
    bad = run_cli("bad.csv")
    assert bad.returncode != 0 and "altered inference file" in bad.stderr
    assert not (unpacked / "bad.csv").exists()
