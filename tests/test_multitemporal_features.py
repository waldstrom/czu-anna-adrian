"""Numerical and partition-boundary invariants for the fixed context experiment.

Synthetic signals test the implementation, not behavioural model performance.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import joblib
import numpy as np
import pandas as pd

from validation_studio.engine import (default_config, _config_errors, _checkpoint_source_fingerprint,
    _eligible, _folds, _prepare, _verify_feature_isolation, predict_csv, run_validation)
from validation_studio.features import count_reconstructed_windows, extract_features, feature_spec
from validation_studio.multitemporal_features import (_DurationMoments, build_context_features,
    CONTEXT_STATISTICS, CONTRAST_STATISTICS)


NS = 1_000_000_000
ORIGIN = pd.Timestamp("2024-08-01T12:00:00Z").value
SENSORS = ["acc_x", "acc_y", "acc_z", "mag_x", "mag_y", "mag_z"]
LABELS = ["Resting", "Standing", "Foraging", "Walking", "Trotting", "Running", "Grooming"]


def context_config():
    config = default_config()
    config.update(timestamp_policy="uniform_within_second", expected_animals=3)
    config["features"]["multitemporal"] = "context_v1"
    config["models"] = ["xgboost"]
    config["tuning"].update(trials=1, threads=1)
    config["validation"]["inner_splits"] = 2
    config["uncertainty"]["bootstrap_repeats"] = 0
    return config


def run_rows(seconds=50, counts=(5, 8, 11, 3), animal="A", session="first", segment=1,
             row_base=0, origin=ORIGIN):
    rows = []
    ordinal = 0
    for second in range(seconds):
        count = counts[second % len(counts)]
        for rank in range(count):
            start = origin+second*NS+rank*NS//count
            end = origin+second*NS+(rank+1)*NS//count
            t = second+rank/count
            row = {"_animal": animal, "_session": session, "_segment": segment,
                "_ordinal": ordinal, "_row_id": row_base+ordinal,
                "_time_ns": start, "_sample_end_ns": end, "_segment_start_ns": origin,
                "_timestamp": pd.Timestamp(start, tz="UTC"), "_source_second_ns": origin+second*NS,
                "_source_bucket": f"{animal}/{session}/{origin+second*NS}", "_bucket_count": count,
                "_sample_duration_seconds": 1/count,
                "_block": f"{segment}:{second//15}", "_label": LABELS[(second//2) % len(LABELS)],
                "_bout": f"{animal}/{session}/{second//2}"}
            for j, column in enumerate(SENSORS):
                row[column] = (j+1)+.3*np.sin(t*(.27+j*.13))+.09*np.cos(t*(.71+j*.05))
            rows.append(row)
            ordinal += 1
    return pd.DataFrame(rows)


def context_arrays(counts, acc_by_second, mag_by_second, vedba_by_second):
    starts, ends, acc, mag, vedba = [], [], [], [], []
    for second, count in enumerate(counts):
        for rank in range(count):
            starts.append(second*NS+rank*NS//count)
            ends.append(second*NS+(rank+1)*NS//count)
            acc.append(acc_by_second[second])
            mag.append(mag_by_second[second])
            vedba.append(vedba_by_second[second])
    return tuple(np.asarray(value) for value in (starts, ends, acc, mag, vedba))


class MultitemporalNumericalTests(unittest.TestCase):
    def test_unequal_row_counts_receive_equal_second_weight_and_population_sd(self):
        arrays = context_arrays([1, 7, 23], [[1,0,0], [2,0,0], [3,0,0]],
                                [[0,4,0], [0,3,0], [0,2,0]], [5,10,15])
        features, meta, first, last = build_context_features(*arrays, np.array([NS]), np.array([2*NS]))
        self.assertEqual(len(features), 55)
        self.assertAlmostEqual(features["ctx_3s__acc_magnitude_mean"][0], 2)
        self.assertAlmostEqual(features["ctx_3s__acc_magnitude_std"][0], np.sqrt(2/3))
        self.assertAlmostEqual(features["ctx_3s__acc_vector_rms"][0], np.sqrt(2/3))
        self.assertAlmostEqual(features["ctx_3s__vedba_mean"][0], 10)
        self.assertAlmostEqual(features["ctx_3s__vedba_std"][0], np.sqrt(50/3))
        self.assertAlmostEqual(features["ctx_3s__vedba_half_change"][0], 20/3)
        self.assertAlmostEqual(features["ctx_3s__mag_magnitude_mean"][0], 3)
        self.assertAlmostEqual(features["ctx_3s__mag_magnitude_std"][0], np.sqrt(2/3))
        self.assertNotAlmostEqual(features["ctx_3s__vedba_mean"][0], np.mean(arrays[-1]))
        self.assertEqual(meta["context_30s_seconds"][0], 3)
        self.assertAlmostEqual(meta["context_30s_fraction"][0], .1)
        np.testing.assert_array_equal(first, [0])
        np.testing.assert_array_equal(last, [30])

    def test_clipped_halves_stay_at_original_midpoint_and_angles_have_sensor_meaning(self):
        arrays = context_arrays([10, 10, 10], [[1,0,0], [0,1,0], [0,1,0]],
                                [[1,0,0], [0,1,0], [0,1,0]], [0,10,10])
        features, meta, _, _ = build_context_features(*arrays, np.array([0]), np.array([NS]))
        self.assertEqual(meta["context_3s_start_ns"][0], 0)
        self.assertEqual(meta["context_3s_end_ns"][0], 2*NS)
        self.assertAlmostEqual(features["ctx_3s__vedba_half_change"][0], 20/3)
        self.assertAlmostEqual(features["ctx_3s__acc_center_angle"][0], 45)
        self.assertAlmostEqual(features["ctx_3s__acc_half_angle"][0], np.degrees(np.arctan2(1,.5)))
        self.assertAlmostEqual(features["ctx_3s__acc_direction_dispersion"][0], 1-np.sqrt(.5))

    def test_constant_large_offset_and_random_partial_intervals_have_stable_variance(self):
        rng = np.random.default_rng(31)
        durations = rng.integers(1, 1000, size=700).astype(np.int64)*1000
        ends = np.cumsum(durations)
        starts = np.r_[0, ends[:-1]]
        deviations = rng.integers(-10, 11, size=(len(starts), 3)).astype(float)
        values = 1e12+deviations
        moments = _DurationMoments(starts, ends, values)
        left = rng.integers(0, int(ends[-1])-1, size=100)
        right = np.array([rng.integers(int(value)+1, int(ends[-1])+1) for value in left])
        means, variances, weights = moments.query(left, right)
        for i, (a, b) in enumerate(zip(left, right)):
            # Direct overlap enumeration is independent of the range tree.
            overlap = np.maximum(0, np.minimum(ends,b)-np.maximum(starts,a))/1e9
            keep = overlap > 0
            centered = deviations[keep]
            expected_mean = np.average(centered, axis=0, weights=overlap[keep])
            expected_variance = np.average((centered-expected_mean)**2, axis=0, weights=overlap[keep])
            np.testing.assert_allclose(means[i], 1e12+expected_mean, rtol=0, atol=.0002)
            np.testing.assert_allclose(variances[i], expected_variance, rtol=1e-12, atol=1e-12)
            self.assertAlmostEqual(weights[i], (b-a)/1e9, places=13)
        constant = _DurationMoments(starts, ends, np.full((len(starts),3), 1e12))
        _, variance, _ = constant.query(left, right)
        np.testing.assert_array_equal(variance, np.zeros_like(variance))

    def test_zero_vectors_and_absent_intervals_are_missing_not_zero_directions(self):
        arrays = context_arrays([5]*4, [[0,0,0]]*4, [[0,0,0]]*4, [0]*4)
        features, _, _, _ = build_context_features(*arrays, np.array([NS]), np.array([2*NS]))
        for name, values in features.items():
            if "dispersion" in name or "angle" in name:
                self.assertTrue(np.isnan(values).all(), name)
            else:
                np.testing.assert_array_equal(values, [0], err_msg=name)
        moments = _DurationMoments(arrays[0], arrays[1], arrays[2])
        mean, variance, weight = moments.query(np.array([NS]), np.array([NS]))
        self.assertTrue(np.isnan(mean).all())
        self.assertTrue(np.isnan(variance).all())
        np.testing.assert_array_equal(weight, [0])

    def test_duration_integrals_match_direct_direction_and_short_long_contrasts(self):
        rows = run_rows(seconds=40)
        starts, ends = rows["_time_ns"].to_numpy(), rows["_sample_end_ns"].to_numpy()
        acc, mag = rows[SENSORS[:3]].to_numpy(), rows[SENSORS[3:]].to_numpy()
        vedba = np.linspace(.1, 2, len(rows))
        center = ORIGIN+20*NS
        features, _, _, _ = build_context_features(starts, ends, acc, mag, vedba, np.array([center]), np.array([center+NS]))
        for width in (3,10,30):
            a, b = center+NS//2-width*NS//2, center+NS//2+width*NS//2
            w = np.maximum(0, np.minimum(ends,b)-np.maximum(starts,a))/1e9
            valid = w > 0
            expected = 1-np.linalg.norm(np.average(acc[valid]/np.linalg.norm(acc[valid],axis=1)[:,None], axis=0, weights=w[valid]))
            self.assertAlmostEqual(features[f"ctx_{width}s__acc_direction_dispersion"][0], expected, places=13)
        for width in (10,30):
            for statistic in CONTRAST_STATISTICS:
                np.testing.assert_allclose(features[f"ctx_3s_minus_{width}s__{statistic}"],
                    features[f"ctx_3s__{statistic}"]-features[f"ctx_{width}s__{statistic}"])

    def test_gap_in_low_level_context_is_rejected_instead_of_bridged(self):
        arrays = list(context_arrays([5]*4, [[1,2,3]]*4, [[2,1,3]]*4, [0]*4))
        arrays = [np.delete(value, 7, axis=0) for value in arrays]
        with self.assertRaisesRegex(ValueError, "continuous"):
            build_context_features(*arrays, np.array([0]), np.array([NS]))


class MultitemporalIsolationTests(unittest.TestCase):
    def test_baseline_49_and_all_eligible_center_ids_remain_exactly_unchanged(self):
        rows, config = run_rows(), context_config()
        selected = rows["_source_second_ns"] == ORIGIN+21*NS
        rows.loc[selected, "_label"] = np.where(np.arange(selected.sum()) % 2, "Resting", "Running")
        base_config = deepcopy(config)
        base_config["features"]["multitemporal"] = "off"
        baseline, augmented = extract_features(rows, base_config), extract_features(rows, config)
        self.assertEqual(len(augmented.X.columns), 104)
        self.assertEqual(len(augmented.X), len(baseline.X))
        self.assertEqual(count_reconstructed_windows(rows, config), len(augmented.X))
        self.assertEqual(augmented.X.columns.tolist(), [item["feature"] for item in feature_spec(config)])
        pd.testing.assert_frame_equal(augmented.X[baseline.X.columns], baseline.X)
        keys = ["animal_id", "session_id", "window_start_ns", "window_end_ns", "raw_start_row", "raw_end_row", "label", "bout_ids"]
        pd.testing.assert_frame_equal(augmented.meta[keys], baseline.meta[keys])
        np.testing.assert_array_equal(augmented.y, baseline.y)
        self.assertFalse(any(name.startswith("context_") or "coverage" in name or "support" in name for name in augmented.X))
        self.assertGreater(augmented.diagnostics["multitemporal"]["coverage"]["30"]["clipped_windows"], 0)

    def test_mixed_label_neighbor_sensors_contribute_but_labels_and_bouts_do_not(self):
        rows, config = run_rows(), context_config()
        config["features"]["smoothing_samples"] = 1
        neighbor = rows["_source_second_ns"] == ORIGIN+21*NS
        rows.loc[neighbor, "_label"] = np.where(np.arange(neighbor.sum()) % 2, "Resting", "Running")
        original = extract_features(rows, config)
        self.assertNotIn(ORIGIN+21*NS, original.meta["window_start_ns"].tolist())
        changed_annotations = rows.copy()
        changed_annotations["_label"] = "unlabelled"
        changed_annotations["_bout"] = [f"irrelevant-{i}" for i in range(len(rows))]
        unlabelled = extract_features(changed_annotations, config)
        index = pd.Index(unlabelled.meta["window_start_ns"]).get_indexer(original.meta["window_start_ns"])
        pd.testing.assert_frame_equal(original.X, unlabelled.X.iloc[index].reset_index(drop=True))
        changed_sensors = rows.copy()
        changed_sensors.loc[neighbor, "mag_x"] += 100
        perturbed = extract_features(changed_sensors, config)
        center = original.meta.index[original.meta["window_start_ns"] == ORIGIN+20*NS][0]
        self.assertNotEqual(original.X.loc[center,"ctx_3s__mag_magnitude_mean"], perturbed.X.loc[center,"ctx_3s__mag_magnitude_mean"])
        local = [name for name in original.X if not name.startswith("ctx_")]
        pd.testing.assert_series_equal(original.X.loc[center,local], perturbed.X.loc[center,local])

    def test_outer_and_inner_training_ignore_extreme_heldout_sensor_changes(self):
        config = context_config()
        rows = pd.concat([run_rows(seconds=24, animal=animal, segment=i+1, row_base=i*10000)
                          for i,animal in enumerate("ABCD")], ignore_index=True)
        outer = _folds(rows, config)[0]
        inner = _folds(outer[1], config, inner=True)[0]
        for _, training, _, _ in [outer, inner]:
            original = extract_features(training, config)
            changed = rows.copy()
            selected = changed["_row_id"].isin(training["_row_id"])
            changed.loc[~selected, SENSORS] = 1e12
            repeated = extract_features(changed.loc[selected], config)
            pd.testing.assert_frame_equal(original.X, repeated.X)
            pd.testing.assert_frame_equal(original.meta, repeated.meta)
            self.assertTrue(_verify_feature_isolation(training, original, config)["passed"])

    def test_other_holes_missing_ordinals_sessions_and_recording_gaps_split_context(self):
        config = context_config()
        config["other_policy"] = "exclude"
        rows = run_rows(seconds=40)
        hole = rows["_source_second_ns"] == ORIGIN+12*NS
        rows.loc[hole,"_label"] = "Other"
        rows = _eligible(rows, config)
        baseline = extract_features(rows, config)
        first_run = baseline.meta["window_start_ns"] < ORIGIN+12*NS
        self.assertTrue((baseline.meta.loc[first_run,"context_30s_end_ns"] <= ORIGIN+12*NS).all())
        after = rows["_source_second_ns"] > ORIGIN+12*NS
        changed = rows.copy()
        changed.loc[after, SENSORS] = 1e12
        repeated = extract_features(changed, config)
        pd.testing.assert_frame_equal(baseline.X.loc[first_run], repeated.X.loc[first_run])
        self.assertTrue(_verify_feature_isolation(rows, baseline, config)["passed"])
        # Different sessions and a genuine recording gap are separate segments.
        others = [run_rows(seconds=10, session="second", segment=2, row_base=10000, origin=ORIGIN),
                  run_rows(seconds=10, session="first", segment=3, row_base=20000, origin=ORIGIN+100*NS)]
        for other in others:
            other[SENSORS] = 1e12
        combined = extract_features(pd.concat([rows,*others], ignore_index=True), config)
        subset = combined.meta["segment_id"] == 1
        pd.testing.assert_frame_equal(baseline.X, combined.X.loc[subset].reset_index(drop=True))

    def test_support_covers_context_and_static_and_sg_with_no_whole_run_exclusion(self):
        rows, config = run_rows(seconds=60), context_config()
        baseline = extract_features(rows, config)
        self.assertEqual(len(baseline.X), 60)
        center = baseline.meta.index[baseline.meta["window_start_ns"] == ORIGIN+30*NS][0]
        row = baseline.meta.loc[center]
        first, last = int(row.support_start_row), int(row.support_end_row)
        context_first = np.searchsorted(rows["_sample_end_ns"], row.context_30s_start_ns, side="right")
        context_last = np.searchsorted(rows["_time_ns"], row.context_30s_end_ns, side="left")-1
        self.assertLess(first, context_first)
        self.assertGreater(last, context_last)
        self.assertLessEqual(rows.loc[first,"_time_ns"], rows.loc[context_first,"_time_ns"]-NS)
        self.assertGreaterEqual(rows.loc[last,"_time_ns"], rows.loc[context_last,"_time_ns"]+NS)
        self.assertTrue(_verify_feature_isolation(rows, baseline, config)["passed"])
        changed = rows.copy()
        outside = (changed["_row_id"] < first) | (changed["_row_id"] > last)
        changed.loc[outside, SENSORS] += 20
        repeated = extract_features(changed, config)
        np.testing.assert_allclose(baseline.X.loc[center], repeated.X.loc[center], rtol=1e-10, atol=1e-10, equal_nan=True)

    def test_strict_config_guard_legacy_default_and_source_fingerprint(self):
        config = context_config()
        self.assertEqual(_config_errors(config), [])
        changes = [({"timestamp_policy":"exact"}, {}), ({"timestamp_policy":"ordered_samples_within_second"}, {}),
            ({}, {"multitemporal":"unknown"}), ({}, {"multitemporal":True}), ({}, {"window_seconds":3}),
            ({}, {"stride_seconds":2}), ({}, {"target_hz":5}), ({}, {"feature_set":"invariant"}),
            ({}, {"include_magnetometer":False}), ({}, {"include_vedba":False}), ({}, {"include_pose":True}),
            ({}, {"transition_policy":"majority"})]
        rows = run_rows(seconds=8)
        for top, feature in changes:
            invalid = deepcopy(config)
            invalid.update(top)
            invalid["features"].update(feature)
            self.assertTrue(_config_errors(invalid), (top,feature))
            with self.assertRaises(ValueError):
                extract_features(rows, invalid)
        invalid = deepcopy(config)
        invalid["validation"]["strategy"] = "blocked_time"
        self.assertTrue(_config_errors(invalid))
        with self.assertRaisesRegex(ValueError, "animal"):
            extract_features(rows, invalid)
        off = deepcopy(config)
        off["features"]["multitemporal"] = "off"
        legacy = deepcopy(off)
        del legacy["features"]["multitemporal"]
        pd.testing.assert_frame_equal(extract_features(rows, off).X, extract_features(rows, legacy).X)
        pd.testing.assert_frame_equal(extract_features(rows, off).meta, extract_features(rows, legacy).meta)
        self.assertEqual(feature_spec(off), feature_spec(legacy))
        self.assertEqual(default_config()["features"]["multitemporal"], "off")
        source = Path(__file__).resolve().parents[1]/"validation_studio"/"multitemporal_features.py"
        self.assertEqual(_checkpoint_source_fingerprint()["files"][source.name], hashlib.sha256(source.read_bytes()).hexdigest())


class MultitemporalModelIntegrationTests(unittest.TestCase):
    def test_tiny_xgboost_nested_run_saved_feature_order_and_unlabelled_inference(self):
        config = context_config()
        config["deployment"]["fit_final"] = True
        raw = pd.concat([run_rows(seconds=14, counts=(4,7,11), animal=animal, segment=i+1, row_base=i*10000)
                         for i,animal in enumerate("ABC")], ignore_index=True)
        data = raw[SENSORS].copy()
        data["animal_id"] = raw["_animal"]
        data["session_id"] = raw["_session"]
        data["timestamp"] = pd.to_datetime(raw["_source_second_ns"], utc=True).astype(str)
        data["Category"] = raw["_label"]
        config["columns"].update(animal_id="animal_id", timestamp="timestamp", session="session_id", label="Category",
                                 **{column:column for column in SENSORS})
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root/"source.csv"
            data.to_csv(source, index=False)
            output = root/"run"
            result = run_validation(source, config, output)
            self.assertEqual(result["status"], "completed")
            self.assertEqual(len(result["folds"]), 3)
            expected = [item["feature"] for item in feature_spec(config)]
            self.assertEqual(len(expected), 104)
            self.assertEqual(pd.read_csv(output/"feature_definitions.csv")["feature"].tolist(), expected)
            manifest = json.loads((output/"pipeline_manifest.json").read_text())
            self.assertEqual(manifest["feature_order"], expected)
            oof = pd.read_csv(output/"predictions_oof.csv")
            self.assertEqual(len(oof), 42)
            self.assertIn("context_30s_fraction", oof)
            isolation = json.loads((output/"partition_isolation.json").read_text())
            self.assertTrue(all(item["training_features"]["multitemporal"] == "context_v1" for item in isolation["outer"]))
            model = output/"models"/"xgboost_final.joblib"
            bundle = joblib.load(model)
            self.assertEqual(bundle["feature_names"], [name for name in expected if name not in bundle["dropped_all_missing_features"]])
            unlabelled = data.loc[data["animal_id"] == "A"].drop(columns="Category")
            unlabelled_path = root/"new_recording.csv"
            unlabelled.to_csv(unlabelled_path, index=False)
            prediction = predict_csv(unlabelled_path, model)
            self.assertEqual(len(prediction), 14)
            self.assertNotIn("label", prediction)
            self.assertIn("context_30s_fraction", prediction)
            self.assertTrue(prediction["prediction"].notna().all())
            # Inference is identical if an unused arbitrary annotation column is present.
            unlabelled["Category"] = [f"must-ignore-{i}" for i in range(len(unlabelled))]
            unlabelled.to_csv(unlabelled_path, index=False)
            repeated = predict_csv(unlabelled_path, model)
            pd.testing.assert_frame_equal(prediction, repeated)
            prepared, audit = _prepare(unlabelled_path, bundle["config"], for_inference=True)
            self.assertTrue(audit["ok"], audit["errors"])
            self.assertEqual(extract_features(prepared, bundle["config"]).X.columns.tolist(), expected)


if __name__ == "__main__":
    unittest.main()


def test_shared_moment_tree_produces_exact_results_across_parallel_window_boundaries():
    rng = np.random.default_rng(932)
    count = 8300
    starts = np.arange(count, dtype=np.int64) * 500_000_000
    centers = starts[:-1:2]
    args = (starts, starts + 500_000_000, rng.normal(size=(count, 3)) + 1e10,
            rng.normal(size=(count, 3)), rng.random(count), centers, centers + NS)
    serial = build_context_features(*args)
    parallel = build_context_features(*args, workers=2)
    for reference, actual in zip(serial[:2], parallel[:2]):
        assert reference.keys() == actual.keys()
        for column in reference:
            np.testing.assert_array_equal(reference[column], actual[column])
    for reference, actual in zip(serial[2:], parallel[2:]):
        np.testing.assert_array_equal(reference, actual)
