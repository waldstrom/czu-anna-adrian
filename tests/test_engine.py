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
from validation_studio.features import extract_features, FeatureBatch, feature_spec, effective_sensor_flags, count_reconstructed_windows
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

    def test_quantized_axis_conversion_preserves_each_invalid_row_and_decimal_commas(self):
        raw = self.raw.copy()
        raw["Acc_x sm"] = " 1,25 "
        raw.loc[[7, 18], "Acc_x sm"] = "unreadable"
        self.write(raw)
        self.config["metadata"]["decimal_separator"] = ","
        rows, audit = _prepare(self.path, self.config)
        sensor_errors = [error for error in audit["errors"] if error["code"] == "invalid_sensor"]
        self.assertEqual([error["rows"] for error in sensor_errors], [[7, 18]])
        np.testing.assert_array_equal(rows.index[rows["acc_x"].isna()], [7, 18])
        self.assertTrue(rows["acc_x"].dropna().eq(1.25).all())

    def test_individual_suffix_holds_reused_and_replacement_loggers_correctly(self):
        data = self.raw.copy()
        source_ids = ["032_DT1", "168_DT2", "172_DT3", "182_DT4", "168_DT5", "172_DT6", "182_DT7"]
        lookup = dict(zip(data["animal_id"].unique(), source_ids))
        data["animal_id"] = data["animal_id"].map(lookup)
        # A new logger on the same animal must stay in that animal's holdout.
        data.loc[data.index[120:240], "animal_id"] = "099_DT1"
        self.write(data)
        config = deepcopy(self.config)
        config["animal_id_policy"] = "logger_individual_suffix"
        rows, audit = _prepare(self.path, config)
        self.assertTrue(audit["ok"], audit["errors"])
        self.assertEqual(set(rows["_animal"]), {f"DT{i}" for i in range(1, 8)})
        self.assertEqual(len(audit["identity"]["crosswalk"]), 8)
        self.assertEqual(rows.loc[rows["_animal"] == "DT1", "_session"].nunique(), 2)
        self.assertEqual({entry["animal_id"] for entry in audit["identity"]["crosswalk"] if entry["logger_id"] == "168"}, {"DT2", "DT5"})
        folds = _folds(rows, audit["config"])
        self.assertEqual(len(folds), 7)
        for _, training, test, _ in folds:
            self.assertFalse(set(training["_animal"]) & set(test["_animal"]))
        held_dt1 = next(test for _, _, test, _ in folds if set(test["_animal"]) == {"DT1"})
        self.assertEqual(set(held_dt1["_row_id"]), set(range(240)))
        features = extract_features(rows, audit["config"])
        self.assertFalse(any("logger" in name or "animal" in name for name in features.X))
        literal = audit_dataset(self.path, self.config)
        self.assertIn("animal_count", {error["code"] for error in literal["errors"]})
        data.loc[0, "animal_id"] = "168_anonymous"
        self.write(data)
        self.assertIn("animal_id_format", {error["code"] for error in audit_dataset(self.path, config)["errors"]})

    def test_raw_axes_are_preferred_and_unused_smoothed_values_not_loaded(self):
        data = self.raw.copy()
        for axis in ["x", "y", "z"]:
            data[f"Acc_{axis}"] = data[f"Acc_{axis} sm"]
            data[f"Acc_{axis} sm"] = "unverified historical export"
        self.write(data)
        inspection = inspect_csv(self.path)
        self.assertEqual(inspection["row_count"], len(data))
        self.assertEqual(len(inspection["preview"]), 8)
        rows, audit = _prepare(self.path, self.config)
        self.assertTrue(audit["ok"], audit["errors"])
        self.assertEqual(audit["config"]["columns"]["acc_x"], "Acc_x")
        self.assertTrue(np.isfinite(rows["acc_x"]).all())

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

    def test_fold_plan_reaccess_preserves_source_order_with_nonconsecutive_indices(self):
        rows, audit = _prepare(self.path, self.config)
        rows = rows.iloc[::-3]
        plan = _folds(rows, audit["config"])
        animals = sorted(rows["_animal"].unique())
        self.assertEqual(len(plan), len(animals))
        for i, (_, train, test, embargo) in enumerate(plan):
            heldout = rows["_animal"].eq(animals[i])
            pd.testing.assert_frame_equal(train, rows.loc[~heldout])
            pd.testing.assert_frame_equal(test, rows.loc[heldout])
            self.assertTrue(embargo.empty)
        test.loc[:, "acc_x"] = 1e10
        pd.testing.assert_frame_equal(plan[-1][2], rows.loc[rows["_animal"].eq(animals[-1])])
        self.assertEqual([x[0] for x in plan[:2]], [1, 2])
        corrupted = rows.copy()
        corrupted.iloc[1, corrupted.columns.get_loc("_row_id")] = corrupted["_row_id"].iloc[0]
        with self.assertRaises(DatasetValidationError):
            _folds(corrupted, audit["config"])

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

    def uniform_source(self):
        source = self.raw.copy()
        source["Time hh:mm:ss"] = source["Time hh:mm:ss"].str.slice(0, 8)
        source["Bookmark number"] = "original"
        # Preserve deliberate later overlapping exports and a source backstep.
        extra = pd.concat([source.iloc[[30]], source.iloc[40:50], source.iloc[40:42]], ignore_index=True)
        extra["Bookmark number"] = "repeated export"
        source = pd.concat([source.drop(index=[0,1,10]), extra], ignore_index=True)
        self.write(source)
        config = deepcopy(self.config)
        config["timestamp_policy"] = "uniform_within_second"
        return source, config

    def test_uniform_timing_uses_actual_counts_retains_rows_labels_and_old_backsteps(self):
        source, config = self.uniform_source()
        rows, audit = _prepare(self.path, config)
        self.assertTrue(audit["ok"], audit["errors"])
        self.assertEqual(len(rows), len(source))
        self.assertEqual(set(rows["_row_id"]), set(range(len(source))))
        self.assertEqual(audit["timestamp_reconstruction"]["rows_deleted"], 0)
        self.assertGreater(audit["timestamp_reconstruction"]["source_backwards_steps"], 0)
        self.assertEqual(audit["timestamp_reconstruction"]["minimum_rows_per_second"], 8)
        self.assertEqual(audit["timestamp_reconstruction"]["maximum_rows_per_second"], 22)
        self.assertAlmostEqual(audit["summary"]["labelled_hours"]*3600, 7*24)
        self.assertAlmostEqual(audit["summary"]["nominal_sample_hours"]*3600, len(source)/10)
        self.assertNotIn("observed_median_hz", audit["summary"])
        repeated = rows.loc[(rows["_animal"] == "001") & (rows["_bucket_count"] == 22)]
        self.assertEqual(repeated["_row_id"].tolist(), sorted(repeated["_row_id"]))
        expected_offsets = np.arange(22, dtype=np.int64)*1_000_000_000//22
        np.testing.assert_array_equal(repeated["_time_ns"]-repeated["_source_second_ns"], expected_offsets)
        self.assertEqual(set(repeated["_bookmark"]), {"original", "repeated export"})
        original_order = rows.sort_values("_row_id")
        self.assertEqual(original_order["_label"].tolist(), source["Category"].tolist())
        np.testing.assert_allclose(original_order["acc_x"], source["Acc_x sm"])

    def test_uniform_features_use_elapsed_windows_actual_counts_and_singleton_rules(self):
        _, config = self.uniform_source()
        config["features"].update(smoothing_samples=1, include_magnetometer=False, include_vedba=False)
        rows, audit = _prepare(self.path, config)
        batch = extract_features(rows, audit["config"])
        self.assertEqual(len(batch.X), 7*24)
        self.assertEqual(count_reconstructed_windows(rows, audit["config"]), len(batch.X))
        self.assertTrue({8,9,10,11,22} <= set(batch.meta["samples_per_window"]))
        self.assertTrue((batch.meta["window_start_ns"] % 1_000_000_000 == 0).all())
        self.assertTrue(_verify_feature_isolation(rows, batch, audit["config"])["passed"])
        window = batch.meta.index[batch.meta["samples_per_window"] == 22][0]
        source = rows.loc[(rows["_animal"] == "001") & (rows["_bucket_count"] == 22)]
        self.assertAlmostEqual(batch.X.loc[window, "acc_x__mean"], source["acc_x"].mean())
        self.assertEqual(batch.meta.loc[window, "raw_samples_per_window"], 22)
        config["features"].update(window_seconds=.1, stride_seconds=.1)
        narrow = extract_features(rows, config)
        singleton = narrow.meta["samples_per_window"] == 1
        self.assertTrue(singleton.any())
        self.assertTrue(narrow.X.loc[singleton, [name for name in narrow.X if not name.endswith("__mean")]].isna().all().all())
        self.assertEqual(count_reconstructed_windows(rows, config), len(narrow.X))

    def test_uniform_source_seconds_are_atomic_in_outer_inner_and_purge_partitions(self):
        _, config = self.uniform_source()
        rows, audit = _prepare(self.path, config)
        animal_folds = _folds(rows, audit["config"])
        self.assertEqual(len(animal_folds), 7)
        for fold in animal_folds:
            self.assertFalse(set(fold[1]["_animal"]) & set(fold[2]["_animal"]))
            self.assertTrue(_split_isolation(fold, audit["config"])["source_seconds_atomic"])
        config["validation"].update(strategy="blocked_time", n_splits=3, block_seconds=4, gap_seconds=.35)
        rows, audit = _prepare(self.path, config)
        self.assertTrue(audit["ok"], audit["errors"])
        for outer in _folds(rows, audit["config"]):
            for item in [outer, *_folds(outer[1], audit["config"], inner=True)]:
                _, train, test, gap = item
                partitions = [set(part["_source_bucket"]) for part in [train, test, gap]]
                self.assertFalse(partitions[0] & partitions[1])
                self.assertFalse(partitions[0] & partitions[2])
                self.assertFalse(partitions[1] & partitions[2])
                self.assertTrue(_split_isolation(item, audit["config"], inner=item is not outer)["passed"])
        invalid = deepcopy(config); invalid["validation"]["block_seconds"] = 1.5
        self.assertFalse(audit_dataset(self.path, invalid)["ok"])
        invalid = deepcopy(config); invalid["columns"]["session"] = "Bookmark number"
        self.assertIn("annotation_bookmark_session", {error["code"] for error in audit_dataset(self.path, invalid)["errors"]})

    def test_uniform_outer_and_inner_filter_support_ignores_heldout_values(self):
        _, config = self.uniform_source()
        config["validation"].update(strategy="blocked_time", n_splits=3, block_seconds=6, gap_seconds=0)
        config["features"].update(smoothing_samples=5, static_window_seconds=2, include_pose=True)
        rows, audit = _prepare(self.path, config)
        outer = _folds(rows, audit["config"])[0]
        inner = _folds(outer[1], audit["config"], inner=True)[0]
        for item in [outer, inner]:
            initial = extract_features(item[1], audit["config"])
            changed = rows.copy()
            selected = changed["_row_id"].isin(item[1]["_row_id"])
            changed.loc[~selected, ["acc_x", "acc_y", "acc_z", "mag_x", "mag_y", "mag_z"]] = 1e12
            repeated = extract_features(changed.loc[selected], audit["config"])
            pd.testing.assert_frame_equal(initial.X, repeated.X)
            pd.testing.assert_frame_equal(initial.meta, repeated.meta)
            self.assertTrue(_verify_feature_isolation(item[1], initial, audit["config"])["passed"])
            self.assertEqual(count_reconstructed_windows(item[1], audit["config"]), len(initial.X))

    def test_uniform_static_clock_does_not_change_with_a_different_nominal_rate(self):
        _, config = self.uniform_source()
        rows, audit = _prepare(self.path, config)
        original = extract_features(rows, audit["config"])
        changed = deepcopy(config)
        changed["sampling_hz"] = 20
        changed["features"]["target_hz"] = 20  # Same retained rows, different nominal rate declaration.
        other_rows, other_audit = _prepare(self.path, changed)
        self.assertTrue(other_audit["ok"], other_audit["errors"])
        result = extract_features(other_rows, other_audit["config"])
        pd.testing.assert_frame_equal(original.X, result.X)
        pd.testing.assert_frame_equal(original.meta, result.meta)
        self.assertAlmostEqual(audit["summary"]["labelled_hours"], other_audit["summary"]["labelled_hours"])
        self.assertAlmostEqual(audit["summary"]["nominal_sample_hours"], 2*other_audit["summary"]["nominal_sample_hours"])
        # Optional thinning is explicit; newly derived signals cannot use rows
        # excluded from the selected thinning phase.
        thinned = deepcopy(config); thinned["features"]["target_hz"] = 5
        initial = extract_features(rows, thinned)
        corrupted = rows.copy()
        corrupted.loc[corrupted["_ordinal"] % 2 != 0, ["acc_x","acc_y","acc_z","mag_x","mag_y","mag_z"]] = 1e12
        repeated = extract_features(corrupted, thinned)
        pd.testing.assert_frame_equal(initial.X, repeated.X)

    def test_uniform_manuscript_discloses_assumed_clock_and_duration_basis(self):
        from validation_studio.manuscript import _sections
        _, config = self.uniform_source()
        _, audit = _prepare(self.path, config)
        (self.root / "audit.json").write_text(json.dumps(audit))
        primary = {"id": "single", "label": "Test fixture", "config": audit["config"], "folder": self.root,
                   "result": {"summary": audit["summary"], "metrics": {}}}
        result = _sections(primary, [primary], {}, self.root, {}, False)
        self.assertIn("1/n", result["text"]["input"])
        self.assertIn("actual exported row count", result["text"]["input"])
        self.assertIn("Repeated/overlapping records and their labels were retained", result["text"]["input"])
        self.assertIn("variable actual retained sample counts", result["text"]["processing"])
        self.assertIn("variable", result["text"]["processing"])
        self.assertNotIn("containing 10 retained samples", result["text"]["processing"])
        self.assertIn("1/n share", result["text"]["common_support"])

    def test_uniform_policy_does_not_overwrite_genuine_subsecond_times(self):
        config = deepcopy(self.config)
        config["timestamp_policy"] = "uniform_within_second"
        self.assertIn("timestamp_reconstruction", {error["code"] for error in audit_dataset(self.path, config)["errors"]})

    @unittest.skipUnless(importlib.util.find_spec("optuna"), "Optuna is required for the integration test")
    def test_uniform_evaluation_exports_all_source_lines_and_never_deduplicates_repeats(self):
        source, config = self.uniform_source()
        config["models"] = ["random_forest"]
        config["validation"].update(strategy="stratified_group", n_splits=3)
        config["features"].update(include_magnetometer=False, include_vedba=False)
        output = self.root / "uniform-run"
        def bounded_params(trial, model):
            return {"n_estimators": trial.suggest_int("n_estimators", 8, 8),
                    "max_depth": trial.suggest_int("max_depth", 3, 3)}
        with patch("validation_studio.engine._suggest_params", side_effect=bounded_params):
            result = run_validation(self.path, config, output)
        self.assertEqual(result["status"], "completed")
        audit = json.loads((output / "timestamp_reconstruction_audit.json").read_text())
        self.assertEqual(audit["source_rows"], len(source))
        self.assertEqual(audit["retained_rows"], len(source))
        self.assertEqual(audit["dropped_rows"], 0)
        self.assertEqual(audit["labels_changed"], 0)
        self.assertGreater(audit["repeated_raw_key_groups"], 0)
        files = {item["filename"] for item in result["artifacts"]}
        self.assertTrue({"timestamp_row_audit.csv", "repeated_sensor_rows.csv", "source_blocks.csv",
                         "overlapping_source_blocks.csv", "timestamp_reconstruction_audit.json"} <= files)
        manifest = pd.read_csv(output / "split_manifest.csv", dtype={"animal_id": str}, keep_default_na=False)
        self.assertEqual(len(manifest), len(source)*3)
        self.assertEqual(set(manifest["partition"]), {"train", "test"})
        self.assertTrue((manifest.groupby(["fold", "source_second_bucket"])["partition"].nunique() == 1).all())
        predictions = pd.read_csv(output / "predictions_oof.csv", keep_default_na=False)
        self.assertTrue({8,9,10,11,22} <= set(predictions["raw_samples_per_window"]))
        self.assertTrue((predictions["window_end_ns"]-predictions["window_start_ns"] == 1_000_000_000).all())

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

