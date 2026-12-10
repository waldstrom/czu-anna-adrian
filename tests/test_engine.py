"""Scientific invariants, not tests that merely repeat implementation.

Run with: python -m unittest discover -s tests -p test_engine.py -v
The integration test uses a tiny synthetic fixture and one tuning trial. Its
scores are not research evidence or a recommendation to use that search budget.
"""
from copy import deepcopy
from datetime import datetime, timedelta
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from validation_studio.engine import (default_config, inspect_csv, audit_dataset, preview_splits,
    run_validation, predict_csv, _prepare, _folds, _eligible, _fit, _predict, ValidationCancelled)
from validation_studio.engine import _verify_feature_isolation, _split_isolation, DatasetValidationError
from validation_studio.features import extract_features, FeatureBatch, feature_spec, effective_sensor_flags
from validation_studio.metrics import evaluate


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.path = self.root / "recordings.csv"
        rng = np.random.default_rng(3)
        ids = ["001", "002", "NA", "3e2", "animal-D", "deer A", "animal-G"]
        records = []
        for animal_index, animal in enumerate(ids):
            for sample in range(240):
                label = "Resting" if sample < 120 else "Foraging"
                if animal == "NA" and sample >= 220:
                    label = "Running"
                timestamp = datetime(2024, 8, 1, 12, 0, 0) + timedelta(seconds=sample/10)
                row = {"animal_id": animal, "Date": timestamp.strftime("%d/%m/%Y"),
                       "Time hh:mm:ss": timestamp.strftime("%H:%M:%S.%f"), "Category": label,
                       "session_id": "first", "weight": 50 + animal_index,
                       "VeDBA": 99999 + sample}
                for i, name in enumerate(["Acc_x sm", "Acc_y sm", "Acc_z sm", "Mag_x", "Mag_y", "Mag_z"]):
                    row[name] = rng.normal((sample >= 120) * .2 + i, .05)
                records.append(row)
        self.raw = pd.DataFrame(records)
        self.raw.to_csv(self.path, index=False)
        self.config = default_config()
        self.config["tuning"].update(trials=1, threads=1)
        self.config["validation"]["inner_splits"] = 2
        self.config["uncertainty"]["bootstrap_repeats"] = 5

    def tearDown(self):
        self.temporary.cleanup()

    def write(self, frame):
        frame.to_csv(self.path, index=False)

    def test_literal_identifiers_and_metadata_never_become_features(self):
        inspection = inspect_csv(self.path)
        self.assertEqual(inspection["suggested_mapping"]["animal_id"], "animal_id")
        rows, audit = _prepare(self.path, self.config)
        self.assertTrue(audit["ok"], audit["errors"])
        self.assertIn("001", rows["_animal"].unique())
        self.assertIn("NA", rows["_animal"].unique())
        self.assertIn("3e2", rows["_animal"].unique())
        batch = extract_features(rows, audit["config"])
        self.assertEqual(len(batch.X), 168)
        self.assertFalse(any("animal" in c or "weight" in c or "label" in c for c in batch.X))
        self.assertEqual(set(batch.X), {s["feature"] for s in feature_spec(audit["config"])})

    def test_missing_numeric_and_duplicate_timestamps_are_errors(self):
        broken = self.raw.copy()
        broken.loc[0, "Acc_x sm"] = np.nan
        self.write(broken)
        self.assertIn("invalid_sensor", {e["code"] for e in audit_dataset(self.path, self.config)["errors"]})
        self.write(pd.concat([self.raw, self.raw.iloc[[0]]], ignore_index=True))
        self.assertIn("duplicate_timestamp", {e["code"] for e in audit_dataset(self.path, self.config)["errors"]})

    def test_acceleration_only_does_not_require_unused_magnetometry(self):
        config = deepcopy(self.config)
        config["features"]["feature_set"] = "acceleration"
        broken_optional = self.raw.copy()
        broken_optional["Mag_x"] = "not recorded"
        self.write(broken_optional)
        rows, audit = _prepare(self.path, config)
        self.assertTrue(audit["ok"], audit["errors"])
        self.assertFalse(any(c.startswith("mag_") for c in extract_features(rows, audit["config"]).X))
        self.assertFalse(effective_sensor_flags(audit["config"])["include_magnetometer"])

    def test_independent_sensor_removals_and_legacy_vedba_are_real(self):
        for feature_set in ["combined", "invariant"]:
            for include_mag, include_vedba in [(True, True), (False, True), (True, False), (False, False)]:
                with self.subTest(feature_set=feature_set, mag=include_mag, vedba=include_vedba):
                    self.write(self.raw)
                    config = deepcopy(self.config)
                    config["features"].update(feature_set=feature_set, include_magnetometer=include_mag,
                                               include_vedba=include_vedba)
                    rows, audit = _prepare(self.path, config)
                    self.assertTrue(audit["ok"], audit["errors"])
                    if include_vedba:
                        batch = extract_features(rows, audit["config"])
                    else:
                        with patch("validation_studio.features.uniform_filter1d", side_effect=AssertionError("Unused static estimate was calculated")):
                            batch = extract_features(rows, audit["config"])
                    spec = feature_spec(audit["config"])
                    self.assertEqual(any(r["family"] == "magnetometry" for r in spec), include_mag)
                    self.assertEqual(any(r["family"] == "VeDBA" for r in spec), include_vedba)
                    self.assertEqual(batch.diagnostics["vedba_computed"], include_vedba)
                    self.assertEqual(batch.diagnostics["static_acceleration_computed"], include_vedba)
                    changed = self.raw.copy()
                    changed["VeDBA"] = "unavailable legacy derivation"
                    if not include_mag:
                        changed = changed.drop(columns=["Mag_x", "Mag_y", "Mag_z"])
                    self.write(changed)
                    modified_rows, modified_audit = _prepare(self.path, audit["config"])
                    self.assertTrue(modified_audit["ok"], modified_audit["errors"])
                    updated = extract_features(modified_rows, modified_audit["config"])
                    pd.testing.assert_frame_equal(batch.X, updated.X)
                    self.assertTrue(_verify_feature_isolation(modified_rows, updated, modified_audit["config"])["passed"])

    def test_disabled_static_filter_has_no_hidden_support_and_pose_can_enable_it(self):
        config = deepcopy(self.config)
        config["features"].update(include_magnetometer=False, include_vedba=False, smoothing_samples=1)
        rows, audit = _prepare(self.path, config)
        batch = extract_features(rows, audit["config"])
        self.assertTrue((batch.meta["raw_start_row"] == batch.meta["support_start_row"]).all())
        self.assertTrue((batch.meta["raw_end_row"] == batch.meta["support_end_row"]).all())
        self.assertTrue(all(r["static_samples"] == 0 for r in feature_spec(audit["config"])))
        alternate = deepcopy(audit["config"])
        alternate["features"]["static_window_seconds"] = 20
        unchanged = extract_features(rows, alternate)
        pd.testing.assert_frame_equal(batch.X, unchanged.X)
        pd.testing.assert_frame_equal(batch.meta, unchanged.meta)
        alternate["features"]["include_pose"] = True
        pose = extract_features(rows, alternate)
        self.assertTrue(pose.diagnostics["static_acceleration_computed"])
        self.assertFalse(pose.diagnostics["vedba_computed"])
        self.assertTrue(any(c.startswith("pitch__") for c in pose.X))
        self.assertFalse(any(c.startswith("vedba__") for c in pose.X))

    def test_saved_config_without_sensor_switches_keeps_previous_features(self):
        legacy = deepcopy(self.config)
        legacy["features"].pop("include_magnetometer")
        legacy["features"].pop("include_vedba")
        self.assertEqual(effective_sensor_flags(legacy), {"include_magnetometer": True, "include_vedba": True})
        self.assertEqual([s["feature"] for s in feature_spec(legacy)], [s["feature"] for s in feature_spec(self.config)])

    def test_outer_animals_are_disjoint_and_inner_groups_stay_inside_training(self):
        preview = preview_splits(self.path, self.config)
        self.assertTrue(preview["ok"], preview["errors"])
        self.assertEqual(len(preview["folds"]), 7)
        test_animals = []
        for fold in preview["folds"]:
            self.assertFalse(set(fold["train_animals"]) & set(fold["test_animals"]))
            self.assertEqual(len(fold["test_animals"]), 1)
            self.assertEqual(fold["test_rows"], 240)
            self.assertEqual(fold["isolation"]["group_unit"], "whole animal")
            self.assertTrue(fold["isolation"]["validation_groups_disjoint"])
            test_animals.extend(fold["test_animals"])
            for inner in fold["inner_folds"]:
                self.assertFalse(set(inner["train_animals"]) & set(inner["test_animals"]))
                self.assertTrue(set(inner["train_animals"] + inner["test_animals"]) <= set(fold["train_animals"]))
        self.assertEqual(len(set(test_animals)), 7)

    def test_heldout_sensor_values_cannot_change_training_features(self):
        rows, audit = _prepare(self.path, self.config)
        train = rows.loc[rows["_animal"] != "001"]
        original = extract_features(train, audit["config"])
        rows.loc[rows["_animal"] == "001", ["acc_x", "acc_y", "acc_z", "mag_x", "mag_y", "mag_z"]] = 1e9
        updated = extract_features(rows.loc[rows["_animal"] != "001"], audit["config"])
        pd.testing.assert_frame_equal(original.X, updated.X)

    def test_block_purging_and_feature_support_respect_partitions(self):
        config = deepcopy(self.config)
        config["validation"].update(strategy="blocked_time", n_splits=3, block_seconds=4, gap_seconds=1)
        rows, audit = _prepare(self.path, config)
        self.assertTrue(audit["ok"])
        for _, train, test, gap in _folds(rows, audit["config"]):
            self.assertFalse(set(train["_row_id"]) & set(test["_row_id"]))
            self.assertGreater(len(gap), 0)
            for partition in [train, test]:
                batch = extract_features(partition, audit["config"])
                allowed = set(partition["_row_id"])
                if len(batch.meta):
                    for column in ["raw_start_row", "raw_end_row", "support_start_row", "support_end_row"]:
                        self.assertTrue(set(batch.meta[column]) <= allowed)

    def test_default_fifteen_second_blocks_are_annotation_independent_and_purged(self):
        config = deepcopy(self.config)
        self.assertEqual(config["validation"]["block_seconds"], 15)
        self.assertEqual(config["validation"]["gap_seconds"], 3)
        config["validation"].update(strategy="blocked_time", n_splits=3)
        rows, audit = _prepare(self.path, config)
        self.assertTrue(audit["ok"], audit["errors"])
        first_animal = rows.loc[rows["_animal"] == "001"]
        self.assertEqual(first_animal.groupby("_block", sort=False).size().tolist(), [150, 90])
        self.assertEqual(first_animal.groupby("_block", sort=False)["_label"].nunique().iloc[0], 2)
        self.assertIn("not verified biological bouts", audit["temporal_block_definition"]["definition"])
        for item in _folds(rows, audit["config"]):
            _, train, test, gap = item
            self.assertTrue(len(gap))
            self.assertFalse(set(train["_block"]) & set(test["_block"]))
            evidence = _split_isolation(item, audit["config"])
            self.assertTrue(evidence["passed"])
            self.assertGreaterEqual(evidence["minimum_train_test_separation_seconds"], 3)
            for inner in _folds(train, audit["config"], inner=True):
                self.assertTrue(set(inner[1]["_row_id"]) <= set(train["_row_id"]))
                self.assertTrue(set(inner[2]["_row_id"]) <= set(train["_row_id"]))
                self.assertTrue(_split_isolation(inner, audit["config"], inner=True)["passed"])

    def test_outer_and_inner_temporal_smoothing_ignore_complement_values(self):
        config = deepcopy(self.config)
        config["validation"].update(strategy="blocked_time", n_splits=3)
        config["features"].update(smoothing_samples=7, static_window_seconds=2, include_pose=True)
        rows, audit = _prepare(self.path, config)
        outer = _folds(rows, audit["config"])[0]
        inner = _folds(outer[1], audit["config"], inner=True)[0]
        for label, item in [("outer", outer), ("inner", inner)]:
            with self.subTest(level=label):
                training_ids = set(item[1]["_row_id"])
                initial = extract_features(item[1], audit["config"])
                changed = rows.copy()
                complement = ~changed["_row_id"].isin(training_ids)
                changed.loc[complement, ["acc_x", "acc_y", "acc_z", "mag_x", "mag_y", "mag_z"]] = 1e12
                repeated = extract_features(changed.loc[changed["_row_id"].isin(training_ids)], audit["config"])
                pd.testing.assert_frame_equal(initial.X, repeated.X)
                pd.testing.assert_frame_equal(initial.meta, repeated.meta)
                self.assertTrue(_verify_feature_isolation(item[1], initial, audit["config"])["passed"])
                self.assertTrue(any(c.startswith("vedba__") for c in initial.X))
                self.assertTrue(any(c.startswith("pitch__") for c in initial.X))

    def test_support_checker_rejects_cross_partition_endpoint(self):
        rows, audit = _prepare(self.path, self.config)
        _, train, test, _ = _folds(rows, audit["config"])[0]
        batch = extract_features(train, audit["config"])
        batch.meta.loc[0, "support_start_row"] = int(test["_row_id"].iloc[0])
        with self.assertRaisesRegex(DatasetValidationError, "outside its assigned"):
            _verify_feature_isolation(train, batch, audit["config"])

    def test_singleton_windows_have_no_fake_high_moments(self):
        config = deepcopy(self.config)
        config["features"].update(window_seconds=.1, stride_seconds=.1, smoothing_samples=1)
        rows, audit = _prepare(self.path, config)
        self.assertTrue(audit["ok"])
        batch = extract_features(rows, audit["config"])
        self.assertTrue(all(c.endswith("__mean") for c in batch.X))
        self.assertEqual(len(batch.X.columns), 7)

    def test_low_rate_features_do_not_use_discarded_high_rate_samples(self):
        config = deepcopy(self.config)
        config["features"].update(target_hz=1, window_seconds=1, stride_seconds=1)
        rows, audit = _prepare(self.path, config)
        original = extract_features(rows, audit["config"])
        skipped = rows["_ordinal"] % 10 != 0
        rows.loc[skipped, ["acc_x", "acc_y", "acc_z", "mag_x", "mag_y", "mag_z"]] += 1e6
        modified = extract_features(rows, audit["config"])
        pd.testing.assert_frame_equal(original.X, modified.X)
        self.assertFalse(original.diagnostics["supplied_vedba_used"])

    def test_correct_accuracy_and_null_absent_class_metrics(self):
        scores = evaluate(np.array(["A", "B", "B"]), np.array(["A", "A", "B"]),
                          np.array([[.9,.1,0], [.8,.2,0], [.1,.9,0]]), ["A", "B", "C"])
        self.assertAlmostEqual(scores["accuracy"], 2/3)
        c = next(record for record in scores["per_class"] if record["label"] == "C")
        self.assertEqual(c["support"], 0)
        self.assertIsNone(c["recall"])
        self.assertIsNone(c["precision"])
        self.assertIsNone(c["f1"])
        self.assertIsNone(c["auc_ovr"])

    def test_imputation_and_encoding_are_fitted_from_training_only(self):
        batch = FeatureBatch(pd.DataFrame({"signal": [1., np.nan, 5.], "undefined": [np.nan]*3}),
                             np.array(["A", "A", "B"]), pd.DataFrame(), {})
        fitted = _fit(batch, "random_forest", {"n_estimators": 5, "max_depth": 2}, self.config, 2)
        self.assertEqual(fitted["feature_names"], ["signal"])
        self.assertEqual(fitted["imputer"].statistics_[0], 3.)
        _, probabilities = _predict(fitted, pd.DataFrame({"signal": [1e9, np.nan], "undefined": [3,4]}), ["A", "B", "C"])
        self.assertTrue(np.array_equal(probabilities[:, 2], np.zeros(2)))
        self.assertEqual(fitted["imputer"].statistics_[0], 3.)

    def test_explicit_second_bucket_reconstruction_is_strict(self):
        seconds = self.raw.copy()
        seconds["Time hh:mm:ss"] = seconds["Time hh:mm:ss"].str.slice(0, 8)
        self.write(seconds)
        exact = audit_dataset(self.path, self.config)
        self.assertFalse(exact["ok"])
        config = deepcopy(self.config)
        config["timestamp_policy"] = "ordered_samples_within_second"
        reconstructed = audit_dataset(self.path, config)
        self.assertTrue(reconstructed["ok"], reconstructed["errors"])
        self.assertTrue(reconstructed["summary"]["timestamp_reconstructed"])
        self.write(seconds.iloc[1:])
        self.assertIn("timestamp_reconstruction", {e["code"] for e in audit_dataset(self.path, config)["errors"]})

    def test_invalid_configuration_fails_the_audit_not_the_process(self):
        for value in [float("nan"), float("inf"), "oops", None]:
            config = deepcopy(self.config)
            config["features"]["window_seconds"] = value
            self.assertFalse(audit_dataset(self.path, config)["ok"])
        config = deepcopy(self.config)
        config["features"] = None
        self.assertFalse(audit_dataset(self.path, config)["ok"])
        for switch in ["include_magnetometer", "include_vedba"]:
            config = deepcopy(self.config)
            config["features"][switch] = 0
            self.assertFalse(audit_dataset(self.path, config)["ok"])

    def test_cancellation_is_not_reported_as_success(self):
        with self.assertRaises(ValidationCancelled):
            run_validation(self.path, self.config, self.root / "cancelled", cancelled=lambda: True)
        self.assertFalse((self.root / "cancelled" / "report.json").exists())

    @unittest.skipUnless(importlib.util.find_spec("optuna"), "Optuna is required for the integration test")
    def test_end_to_end_artifacts_and_unlabelled_final_inference(self):
        config = deepcopy(self.config)
        config["models"] = ["random_forest"]
        config["validation"].update(strategy="stratified_group", n_splits=3)
        config["deployment"]["fit_final"] = True
        config["features"].update(include_magnetometer=False, include_vedba=False)
        out = self.root / "run"
        result = run_validation(self.path, config, out)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(len(result["folds"]), 3)
        self.assertEqual(len(result["metrics"]["random_forest"]["per_animal"]), 7)
        for name in ["split_manifest.csv", "predictions_oof.csv", "tuning_trials.csv", "feature_definitions.csv", "environment.json", "pipeline_manifest.json", "partition_isolation.json"]:
            self.assertTrue((out / name).is_file(), name)
        isolation = json.loads((out / "partition_isolation.json").read_text())
        self.assertEqual(len(isolation["outer"]), 3)
        self.assertTrue(all(f["training_features"]["filter_support_within_partition"] for f in isolation["outer"]))
        self.assertTrue(all(i["within_outer_training"] for f in isolation["outer"] for i in f["inner"]))
        self.assertEqual(len(isolation["deployment_inner"]), 2)
        trials = pd.read_csv(out / "tuning_trials.csv")
        self.assertEqual((trials["phase"] == "evaluation").sum(), 3)
        self.assertEqual((trials["phase"] == "deployment").sum(), 1)
        novel = self.raw.loc[self.raw["animal_id"] == "001"].drop(columns=["Category", "Mag_x", "Mag_y", "Mag_z", "VeDBA"])
        new_path = self.root / "unlabelled.csv"
        novel.to_csv(new_path, index=False)
        prediction = predict_csv(new_path, out / "models/random_forest_final.joblib")
        self.assertEqual(len(prediction), 24)
        self.assertTrue(prediction["prediction"].notna().all())
        self.assertNotIn("label", prediction)
        self.assertIn("probability_0", prediction)
        json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()

