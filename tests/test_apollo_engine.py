"""Exercise actual model fitting, deterministic folds, assembly and checkpoint verification."""
from copy import deepcopy
import csv
import json
import os
import subprocess
import sys
import zipfile

import joblib
import numpy as np
import pandas as pd
import pytest

from validation_studio import engine, screening


@pytest.fixture
def small_study(tmp_path):
    config = engine.default_config()
    config.update(expected_animals=3, input_stage="raw", models=["xgboost"])
    config["validation"]["inner_splits"] = 2
    config["tuning"].update(threads=1, trials=1)
    config["uncertainty"]["bootstrap_repeats"] = 4
    rng = np.random.default_rng(47)
    records = []
    for animal in ("001", "A", "NA"):
        for index in range(80):
            label = "Resting" if index < 40 else "Walking"
            row = {"Animal_ID": animal, "timestamp": str(pd.Timestamp("2024-01-01") + pd.Timedelta(milliseconds=100*index)),
                   "Category": label}
            for axis in ("Acc_x", "Acc_y", "Acc_z", "Mag_x", "Mag_y", "Mag_z"):
                row[axis] = rng.normal(int(label == "Walking"), .2)
            records.append(row)
    path = tmp_path / "tiny.csv"
    pd.DataFrame(records).to_csv(path, index=False)
    return path, config


def test_fixed_folds_are_independent_verified_and_never_retuned_or_refitted(small_study, tmp_path, monkeypatch):
    path, config = small_study
    execution = {"preset": "loao", "device": "cpu"}
    original_folds = engine._folds
    def outer_only(rows, settings, inner=False):
        assert not inner, "Fixed LOAO must not generate inner partitions"
        return original_folds(rows, settings)
    monkeypatch.setattr(engine, "_folds", outer_only)
    monkeypatch.setattr(engine, "_suggest_params", lambda *a: pytest.fail("Fixed LOAO must not start a study"))

    serial = engine.run_validation(path, config, tmp_path / "reference", execution=execution)
    folders = {i: tmp_path / f"fold_{i}" for i in (3, 1, 2)}
    for fold, folder in folders.items():
        job = engine.run_validation(path, config, folder, execution=execution, outer_fold=fold)
        assert job["computed_folds"] == [fold]
        assert not (folder / "split_manifest.csv").exists()
        assert not (folder / "report.json").exists()

    monkeypatch.setattr(engine, "_fit", lambda *a, **kw: pytest.fail("Verified outer fold was refitted"))
    resumed = engine.run_validation(path, config, folders[2], resume=True, execution=execution, outer_fold=2)
    assert resumed["reused_folds"] == [2]
    with pytest.raises(ValueError, match="exactly one completed"):
        engine.run_validation(path, config, tmp_path / "missing", execution=execution, verified_folds={1: folders[1]})
    out = tmp_path / "assembled"
    result = engine.run_validation(path, config, out, execution=execution, verified_folds=folders)
    assert result["evaluation_kind"] == "fixed_loao"
    assert result["resume"]["computed_folds"] == [] and result["resume"]["reused_folds"] == [1, 2, 3]
    assert result["partition_isolation"]["inner_folds_checked"] == 0
    assert result["metrics"] == serial["metrics"]
    assert (out / "predictions_oof.csv").read_bytes() == (tmp_path / "reference" / "predictions_oof.csv").read_bytes()
    mapping = pd.read_csv(out / "split_manifest.csv")
    assert len(mapping) == 240 and list(mapping["heldout_fold"].value_counts().sort_index()) == [80, 80, 80]
    assert all(record["inner_folds"] == [] for record in result["folds"])
    evidence = json.loads((out / "metrics_folds.json").read_text())
    assert all(v["selected_params"] == screening.FIXED_PARAMS["xgboost"] and v["inner_score"] is None for v in evidence)
    assert all(v["fit_backend"]["actual_device"] == "cpu" for v in evidence)
    with pytest.raises(ValueError, match="incompatible checkpoint identity"):
        engine.run_validation(path, config, tmp_path / "incompatible", execution={**execution, "model_index": 1},
                              verified_folds=folders)
    bad = folders[2] / ".checkpoints" / "fold_02" / "state.json"
    bad.write_text("{}")
    with pytest.raises(ValueError, match="Missing or changed checkpoint artifact"):
        engine.run_validation(path, config, tmp_path / "corrupt", execution=execution, verified_folds=folders)


@pytest.mark.parametrize("pooling,model", [("off", "xgboost"), ("locomotion", "random_forest")])
def test_seven_animal_nested_shards_and_standalone_deployment(tmp_path, monkeypatch, pooling, model):
    path = tmp_path / "seven.csv"
    labels = ["0", "Foraging", "Resting", "Running", "Sleeping", "Trotting", "Vigilance", "Walking"]
    t = np.arange(len(labels)*20)
    raw = pd.concat([pd.DataFrame({
        "animal": f"DT{i}", "timestamp": pd.date_range("2024-08-15T12:00:00", periods=len(t), freq="100ms"),
        "label": np.array(labels)[t // 20], "ax": np.sin(t/3)+i, "ay": np.cos(t/4), "az": 1.,
        "mx": np.sin(t/7), "my": np.cos(t/8), "mz": 5.}) for i in range(1, 8)])
    raw.to_csv(path, index=False)
    config = engine.default_config()
    config.update(input_stage="raw", models=[model], timestamp_policy="exact_elapsed",
                  unlabelled_policy="context_only", label_pooling=pooling)
    config["deployment"]["fit_final"] = True
    config["tuning"].update(trials=2, threads=1)
    config["validation"]["inner_splits"] = 2
    config["uncertainty"]["bootstrap_repeats"] = 2
    # In the two-model scientific design RF is model 1; splitting the job
    # graph must preserve that offset for outer, inner and deployment seeds.
    reference_config = deepcopy(config)
    if model == "random_forest":
        reference_config["models"] = ["xgboost", "random_forest"]
    execution = {"preset": "full", "device": "cpu", "model_index": reference_config["models"].index(model)}
    monkeypatch.setattr(engine, "_suggest_params", lambda trial, name: {
        "n_estimators": trial.suggest_int("n_estimators", 3, 5), "max_depth": trial.suggest_int("max_depth", 2, 3)})
    reference = tmp_path / "reference"
    engine.run_validation(path, reference_config, reference)
    original = engine._training_inputs
    training_cohorts = []
    def measure(batch, settings):
        training_cohorts.append(set(batch.meta["animal_id"]))
        return original(batch, settings)
    monkeypatch.setattr(engine, "_training_inputs", measure)
    shards = {}
    for fold in range(1, 8):
        folder = tmp_path / f"shard_{fold}"
        training_cohorts.clear()
        events = []
        engine.run_validation(path, config, folder, execution=execution, outer_fold=fold, progress=events.append)
        final_trial = [event for event in events if event["stage"] == "tuning"][-1]
        assert (final_trial["completed"], final_trial["total"]) == (2, 2)
        assert events[-1]["stage"] == "fold_checkpoint" and events[-1]["total"] == 7
        # Both trials use the same inner-training imputer within each split.
        assert len(training_cohorts) == 3  # two inner partitions and the final outer fit
        assert all(f"DT{fold}" not in cohort for cohort in training_cohorts)
        shards[fold] = folder
        assert not (folder / f"models/{model}_final.joblib").is_file()
    out = tmp_path / "full"
    training_cohorts.clear()
    result = engine.run_validation(path, config, out, execution=execution, verified_folds=shards)
    assert len(training_cohorts) == 3 and len(training_cohorts[-1]) == 7
    assert result["partition_isolation"]["inner_folds_checked"] == 14
    assert result["inference"]["models"] == [model]
    assert len(result["inference"]["classes"]) == (7 if pooling == "off" else 6)
    final = joblib.load(out / f"models/{model}_final.joblib")
    assert final["fit_backend"].get("actual_device", final["fit_backend"].get("device")) == "cpu"
    for filename in ("predictions_oof.csv", "tuning_trials.csv"):
        with (reference / filename).open(newline="") as stream:
            expected_records = [r for r in csv.DictReader(stream) if r["model"] == model]
        with (out / filename).open(newline="") as stream:
            assert list(csv.DictReader(stream)) == expected_records

    bundle = tmp_path / "standalone"
    with zipfile.ZipFile(out / "inference_bundle.zip") as archive:
        archive.extractall(bundle)
    unlabelled = tmp_path / "unlabelled.csv"
    raw[raw.animal == "DT1"].drop(columns="label").to_csv(unlabelled, index=False)
    subprocess.run([sys.executable, "predict.py", model, str(unlabelled), "pred.csv"], cwd=bundle,
                   env={**os.environ, "PYTHONPATH": ""}, check=True, capture_output=True, text=True)
    actual = pd.read_csv(bundle / "pred.csv")
    expected = engine.predict_csv(unlabelled, reference / f"models/{model}_final.joblib")
    assert actual.prediction.tolist() == expected.prediction.tolist()
    np.testing.assert_allclose(actual.filter(regex="^probability_"), expected.filter(regex="^probability_"))
