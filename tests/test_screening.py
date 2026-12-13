"""Scientific contracts for fast screening and revised-source local reruns.

The miniature recordings pass through the real revised TXT importer and feature
pipeline. Model spies count fits and inspect partitions rather than replacing
the scientific computation with canned scores.
"""
from copy import deepcopy
import builtins
import csv
import json

import numpy as np
import pandas as pd
import pytest
from openpyxl import Workbook

from validation_studio import engine, revision_data, screening
from validation_studio.features import FeatureBatch, extract_features
from validation_studio.importance import heldout_multiscale_importance


STUDY_LABELS = {"Foraging", "Resting", "Running", "Sleeping", "Trotting", "Vigilance", "Walking"}
TARGET_KEYS = ["animal_id", "session_id", "raw_start_row", "raw_end_row", "window_start_ns", "window_end_ns"]


@pytest.fixture
def revised_study(tmp_path):
    """Seven real-import miniature logger recordings, including Other and 0."""
    raw = tmp_path / "raw"
    raw.mkdir()
    book = Workbook()
    for code, label in enumerate(revision_data.BEHAVIORS, 1):
        book.active.append([None, f"{label},{code}.000000"])
    explanation = tmp_path / "explanation_revision_data.xlsx"
    book.save(explanation)
    header = ["Filename", *revision_data.RAW_AXES, "Date", "Time hh:mm:ss.ddd", "Marked event"]
    codes = (1, 2, 3, 4, 5, 6, 8)
    start = pd.Timestamp("2024-08-13T12:00:00.181")
    for animal in range(1, 8):
        source_name = f"032_DT{animal}"
        with (raw / f"{source_name}.txt").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, delimiter="\t")
            writer.writerow(header)
            for second in range(84):
                code = 0 if second < 7 else codes[(second - 7) // 10] if second < 77 else 7
                for sample in range(10):
                    elapsed = second + sample / 10
                    stamp = start + pd.Timedelta(round(elapsed * 1000), unit="ms")
                    amplitude = .1 + .03 * code
                    axes = [amplitude * np.sin(2 * np.pi * 1.7 * elapsed) + animal * .01,
                            .1 * np.cos(2 * np.pi * .4 * elapsed), 1 + .03 * np.sin(elapsed / 3),
                            20 + np.sin(elapsed / 5), 2 + np.cos(elapsed / 7), 30 + np.sin(elapsed / 9)]
                    writer.writerow([source_name, *axes, stamp.strftime("%d/%m/%Y"),
                                     stamp.strftime("%H:%M:%S.%f")[:-3], f"{code}.000000"])
    path = tmp_path / "imported" / "input.csv"
    imported = revision_data.import_revision_dataset(raw, path, explanation)
    config = engine._merge(engine.default_config(), imported["profile"]["config"])
    config["models"] = ["xgboost"]
    config["tuning"].update(threads=1, trials=24)
    config["importance"]["enabled"] = False
    frame, audit = engine._prepare(path, config)
    assert audit["ok"], audit["errors"]
    assert set(audit["summary"]["modelled_classes"]) == STUDY_LABELS
    return path, config, frame, audit


@pytest.mark.parametrize("strategy,width,block", [
    ("leave_one_animal_out", 2, 15),
    ("leave_one_animal_out", 3, 15),
    ("blocked_time", 1, 15),
    ("blocked_time", 1, 60),
])
def test_old_local_tests_accept_revised_context_without_cross_partition_signal(revised_study, strategy, width, block):
    path, config, _, _ = revised_study
    config["features"].update(window_seconds=width, stride_seconds=width, multitemporal="off", motion="off")
    config["validation"].update(strategy=strategy, n_splits=3, block_seconds=block, gap_seconds=3)
    frame, audit = engine._prepare(path, config)
    assert audit["ok"], audit["errors"]
    assert "0" in set(frame["_label"])
    _, train, test, _ = engine._folds(engine._eligible(frame, config), config)[0]
    before = extract_features(train, config, training=True)
    heldout = extract_features(test, config)
    assert not before.X.empty and not heldout.X.empty
    assert set(before.y) <= STUDY_LABELS and set(heldout.y) <= STUDY_LABELS
    assert "0" not in set(before.y) | set(heldout.y)
    assert engine._verify_feature_isolation(train, before, config)["passed"]
    assert engine._verify_feature_isolation(test, heldout, config)["passed"]
    assert set(train["_row_id"]).isdisjoint(test["_row_id"])

    # Change only held-out sensor values in the canonical imported file. The
    # same training rows must yield exactly the same filtered/statistical data.
    changed = pd.read_csv(path, keep_default_na=False)
    changed.loc[test["_row_id"], ["Acc_x", "Acc_y", "Acc_z"]] += 100
    changed.to_csv(path, index=False)
    new_frame, new_audit = engine._prepare(path, config)
    assert new_audit["ok"], new_audit["errors"]
    new_train = new_frame.loc[new_frame["_row_id"].isin(train["_row_id"])]
    after = extract_features(new_train, config, training=True)
    pd.testing.assert_frame_equal(before.X, after.X)
    pd.testing.assert_frame_equal(before.meta, after.meta)


@pytest.mark.parametrize("change", [
    {"features": {"multitemporal": "context_v1"}, "validation": {"strategy": "blocked_time"}},
    {"features": {"multitemporal": "context_v1", "window_seconds": 2, "stride_seconds": 2}},
    {"training": {"rare_phase_augmentation": True}, "validation": {"strategy": "blocked_time"}},
    {"training": {"rare_phase_augmentation": True}, "features": {"window_seconds": 2, "stride_seconds": 2}},
    {"label_pooling": "locomotion", "validation": {"strategy": "blocked_time"}},
])
def test_old_local_compatibility_does_not_relax_richer_experiment_guards(revised_study, change):
    _, config, _, _ = revised_study
    assert engine._config_errors(engine._merge(config, change))


def test_screening_selection_is_frozen_by_coverage_and_not_model_scores(revised_study):
    _, _, _, audit = revised_study
    chosen = screening.select_screening_animals(audit, count=2)
    assert len(chosen) == 2 and len(set(chosen)) == 2
    assert set(chosen) <= {f"DT{i}" for i in range(1, 8)}
    noisy = deepcopy(audit)
    noisy["coverage"].reverse()
    noisy["animals"].reverse()
    noisy["metrics"] = {animal: {"accuracy": 1 if animal in chosen else 0} for animal in (f"DT{i}" for i in range(1, 8))}
    assert screening.select_screening_animals(noisy, count=2) == chosen
    assert audit.get("metrics") is None


def test_screening_selection_keeps_unique_training_class_source(revised_study):
    _, _, _, audit = revised_study
    constrained = deepcopy(audit)
    constrained["coverage"] = [r for r in constrained["coverage"] if r["label"] != "Sleeping" or r["animal_id"] == "DT7"]
    for row in constrained["animals"]:
        if row["animal_id"] != "DT7":
            row["classes"] = [label for label in row["classes"] if label != "Sleeping"]
    chosen = screening.select_screening_animals(constrained, count=2)
    assert "DT7" not in chosen


def test_screening_fits_once_without_optuna_and_records_fixed_cohort(revised_study, tmp_path, monkeypatch):
    path, config, _, _ = revised_study
    config["training"].update(rare_phase_augmentation=True, class_weight="mild")
    frozen = deepcopy(config)
    calls = []
    actual_fit = engine._fit
    actual_import = builtins.__import__

    def forbid_optuna(name, *args, **kwargs):
        if name == "optuna" or name.startswith("optuna."):
            raise AssertionError("Fast screening must not import or initialize Optuna")
        return actual_import(name, *args, **kwargs)

    def fit(batch, model_name, params, resolved_config, seed):
        calls.append({"animals": set(batch.meta["animal_id"]), "augmented": int(batch.meta["augmented_phase"].sum()),
                      "params": deepcopy(params), "model": model_name})
        return actual_fit(batch, model_name, params, resolved_config, seed)

    monkeypatch.setattr(builtins, "__import__", forbid_optuna)
    monkeypatch.setattr(engine, "_fit", fit)
    monkeypatch.setattr(engine, "_suggest_params", lambda *args, **kwargs: pytest.fail("Screening must not sample tuning parameters"))
    folder = tmp_path / "screen"
    events = []
    result = screening.run_screening(path, config, folder, heldout_animals=["DT6", "DT7"], progress=events.append)
    stages = [event["stage"] for event in events]
    assert stages.index("feature_extract") < stages.index("screening_fit") < stages.index("predict") < stages.index("screening_metrics")
    predicted = next(event for event in events if event["stage"] == "predict")
    assert predicted["model"] == "xgboost" and predicted["windows"] == result["folds"][0]["test_windows"]
    assert len(calls) == 1
    assert calls[0]["animals"] == {"DT1", "DT2", "DT3", "DT4", "DT5"}
    assert calls[0]["augmented"] > 0
    assert calls[0]["params"] == screening.FIXED_PARAMS["xgboost"]
    assert config == frozen
    assert result["evaluation_kind"] == "screening" and result["phase"] == "screening"
    assert result["summary"]["strategy"] == "fixed_animal_holdout"
    assert result["summary"]["outer_folds"] == 1
    assert len(result["folds"]) == 1
    assert set(result["folds"][0]["test_animals"]) == {"DT6", "DT7"}
    assert set(result["folds"][0]["train_animals"]) == calls[0]["animals"]
    assert not result["metrics"]["xgboost"].get("bootstrap", {}).get("intervals")
    predictions = pd.read_csv(folder / "predictions_oof.csv")
    assert set(predictions["animal_id"]) == {"DT6", "DT7"}
    assert set(predictions["label"]) == STUDY_LABELS
    assert not predictions["augmented_phase"].any()
    assert not predictions.duplicated(TARGET_KEYS).any()
    assert (folder / "screening.json").is_file()
    assert result["screening"]

    # A matching completed screen is reusable; its predictions are never
    # recast as a completed tuned CV fold.
    repeated = screening.run_screening(path, config, folder, heldout_animals=["DT6", "DT7"], resume=True)
    assert len(calls) == 1
    assert repeated["evaluation_kind"] == "screening"
    with pytest.raises(ValueError):
        screening.run_screening(path, config, folder, heldout_animals=["DT5", "DT7"], resume=True)
    completion_path = folder / "screening_completion.json"
    original_completion = completion_path.read_text(encoding="utf-8")
    complete = json.loads(original_completion)
    for corrupted in ({**complete, "signature": "wrong"}, {**complete, "files": {}}):
        completion_path.write_text(json.dumps(corrupted), encoding="utf-8")
        with pytest.raises(ValueError):
            screening.run_screening(path, config, folder, heldout_animals=["DT6", "DT7"], resume=True)
    completion_path.write_text(original_completion, encoding="utf-8")
    with (folder / "predictions_oof.csv").open("a", encoding="utf-8") as stream:
        stream.write("\n")
    with pytest.raises(ValueError):
        screening.run_screening(path, config, folder, heldout_animals=["DT6", "DT7"], resume=True)
    assert len(calls) == 1


def test_screening_pooling_keeps_exact_same_targets(revised_study, tmp_path):
    path, config, _, _ = revised_study
    ordinary_dir, pooled_dir = tmp_path / "seven", tmp_path / "six"
    screening.run_screening(path, config, ordinary_dir, heldout_animals=["DT6", "DT7"])
    pooled_config = deepcopy(config)
    pooled_config["label_pooling"] = "locomotion"
    screening.run_screening(path, pooled_config, pooled_dir, heldout_animals=["DT6", "DT7"])
    seven = pd.read_csv(ordinary_dir / "predictions_oof.csv")
    six = pd.read_csv(pooled_dir / "predictions_oof.csv")
    pd.testing.assert_frame_equal(seven[TARGET_KEYS], six[TARGET_KEYS])
    assert seven["label"].replace({"Running": "Fast locomotion", "Trotting": "Fast locomotion"}).equals(six["label"])
    assert "Fast locomotion" in set(six["label"])
    assert not {"Running", "Trotting"} & set(six["label"])


def test_screening_rejects_missing_or_all_animals_before_fit(revised_study, tmp_path, monkeypatch):
    path, config, _, _ = revised_study
    monkeypatch.setattr(engine, "_fit", lambda *args, **kwargs: pytest.fail("Invalid holdouts must fail before fitting"))
    for index, heldout in enumerate((["DT8"], [f"DT{i}" for i in range(1, 8)])):
        with pytest.raises(ValueError):
            screening.run_screening(path, config, tmp_path / f"invalid{index}", heldout_animals=heldout)


def test_temporal_screen_is_explicitly_within_animal(revised_study, tmp_path):
    path, config, _, _ = revised_study
    config["validation"].update(strategy="blocked_time", n_splits=3, block_seconds=15, gap_seconds=3)
    folder = tmp_path / "temporal"
    result = screening.run_screening(path, config, folder, heldout_animals=["DT6", "DT7"])
    assert result["summary"]["strategy"] == "fixed_temporal_holdout"
    assert result["evaluation_kind"] == "screening"
    fold = result["folds"][0]
    assert set(fold["train_animals"]) & set(fold["test_animals"])
    isolation = json.loads((folder / "partition_isolation.json").read_text())
    assert isolation["training_features"]["passed"]
    assert isolation["test_features"]["passed"]
    assert isolation["raw_split"]["passed"]
    assert result["screening"]["tuning_trials"] == 0
    assert "within-animal" in result["screening"]["selection"]
    assert set(pd.read_csv(folder / "predictions_oof.csv")["label"]) <= STUDY_LABELS


def test_fast_group_importance_keeps_all_rare_targets_and_signed_effects():
    X = pd.DataFrame({"acc_x__mean": [-1., -2., -3., 1., 2., 3.],
                      "ctx_3s__acc_magnitude_mean": [-2., -4., -6., 2., 4., 6.]})
    y = np.array(["Running"] * 3 + ["Vigilance"] * 3)
    batch = FeatureBatch(X, y, pd.DataFrame(), {})
    config = engine.default_config()
    config["importance"].update(repeats=1, max_samples=1, individual_features=False)
    spec = [{"feature": name, "family": "acceleration"} for name in X]

    def predict(bundle, table, classes):
        return np.where(table["acc_x__mean"] < 0, "Vigilance", "Running"), None

    rows = heldout_multiscale_importance({"feature_names": list(X)}, batch,
        ["Running", "Vigilance"], config, 1, "xgboost", lambda: None, predict, spec)
    assert rows
    assert {row["scope"] for row in rows} == {"sensor_family", "context_scale"}
    assert all(row["n_evaluated"] == 6 and row["support"] == 3 for row in rows)
    assert any(row["macro_f1_drop"] < 0 for row in rows)
