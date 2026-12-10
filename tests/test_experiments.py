"""Campaign safeguards and matched-time comparisons on synthetic data."""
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

from validation_studio.engine import default_config, DatasetValidationError
from validation_studio.experiments import (default_plan, plan_experiments, run_campaign,
    _project_predictions, _common_comparison, _scores_from_matrices, _evaluation_key)


class CampaignTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.path = self.root/"synthetic.csv"
        rows = []
        rng = np.random.default_rng(9)
        for animal in ["001", "002", "NA", "deer-D", "deer-E", "deer-F", "deer-G"]:
            for i in range(90):
                label = ["Resting", "Foraging", "Walking"][i//30]
                row = {"animal_id": animal, "timestamp": (datetime(2024, 8, 1, 12)+timedelta(seconds=i/10)).isoformat(timespec="milliseconds"),
                       "session_id": "first", "behavior": label}
                for j, name in enumerate(["acc_x", "acc_y", "acc_z", "mag_x", "mag_y", "mag_z"]):
                    row[name] = j + (i//30)*.4 + rng.normal(0, .03)
                rows.append(row)
        self.raw = pd.DataFrame(rows)
        self.raw.to_csv(self.path, index=False)
        self.config = default_config()
        self.config["input_stage"] = "raw"
        self.config["models"] = ["random_forest"]
        self.config["tuning"].update(trials=1, threads=1)
        self.config["validation"]["inner_splits"] = 2
        self.config["uncertainty"]["bootstrap_repeats"] = 5
        self.minimal = {"temporal_windows": [], "acquisition_hz": [], "feature_sets": [],
                        "pose_addition": False, "other_policies": [], "temporal_holdout": False}

    def tearDown(self):
        self.temporary.cleanup()

    def test_review_preset_has_twelve_unique_runs_with_explicit_sensor_removals(self):
        config = deepcopy(self.config)
        config["models"] = ["xgboost", "random_forest"]
        config["tuning"]["trials"] = 20
        config["validation"]["inner_splits"] = 3
        plan = plan_experiments(self.path, config, default_plan())
        self.assertTrue(plan["can_run"], plan)
        self.assertEqual(plan["workload"]["runs"], 12)
        self.assertEqual(plan["workload"]["optimisation_trials"], 3360)
        self.assertEqual(plan["workload"]["inner_fits_estimate"], 10080)
        self.assertEqual(plan["workload"]["model_fits"], 10248)
        baseline = next(s for s in plan["scenarios"] if s["id"] == "baseline")
        self.assertEqual({a["requested_id"] for a in baseline["aliases"]}, {"window-1s", "rate-10hz", "sensors-combined"})
        for comparison in plan["comparisons"]:
            self.assertTrue(comparison["same_test_groups"])

    def test_four_sensor_combinations_reuse_acceleration_variant(self):
        from validation_studio.features import effective_sensor_flags
        plan = plan_experiments(self.path, self.config, {**self.minimal,
            "feature_sets": ["acceleration"], "sensor_ablations": ["without_magnetometer", "without_vedba", "without_both"]})
        self.assertTrue(plan["can_run"], plan)
        self.assertEqual(plan["workload"]["runs"], 4)
        counts = {tuple(effective_sensor_flags(s["config"]).values()): s["feature_count"] for s in plan["scenarios"]}
        self.assertEqual(counts, {(True, True): 49, (False, True): 28, (True, False): 42, (False, False): 21})
        acceleration = next(s for s in plan["scenarios"] if s["id"] == "sensors-acceleration")
        self.assertIn("sensor_ablation", acceleration["groups"])
        self.assertEqual(acceleration["aliases"][0]["requested_id"], "ablation-without-magnetometer")

    def test_removals_need_full_baseline_and_old_plans_stay_frozen(self):
        old = plan_experiments(self.path, self.config, self.minimal)
        self.assertEqual(old["plan"]["sensor_ablations"], [])
        self.assertEqual(old["workload"]["runs"], 1)
        config = deepcopy(self.config)
        config["features"]["include_vedba"] = False
        plan = plan_experiments(self.path, config, {**self.minimal, "sensor_ablations": ["without_vedba"]})
        self.assertFalse(plan["can_run"])
        self.assertIn("baseline containing both", " ".join(plan["scenarios"][1]["errors"]))

    def test_actual_four_arm_campaign_has_matched_support_and_true_feature_removal(self):
        config = deepcopy(self.config)
        config["validation"].update(strategy="stratified_group", n_splits=2)
        output = self.root / "sensor-campaign"
        result = run_campaign(self.path, config, {**self.minimal,
            "sensor_ablations": ["without_magnetometer", "without_vedba", "without_both"]}, output)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(len(result["scenarios"]), 4)
        metrics = pd.read_csv(output / "scenario_metrics.csv")
        self.assertEqual(set(zip(metrics["include_magnetometer"], metrics["include_vedba"])),
                         {(True, True), (False, True), (True, False), (False, False)})
        coverage = pd.read_csv(output / "support_comparisons.csv")
        self.assertEqual(len(coverage), 3)
        self.assertTrue(coverage["same_test_groups"].all())
        self.assertTrue((coverage["common_samples"] == coverage["baseline_samples"]).all())
        self.assertTrue((coverage["common_samples"] == coverage["scenario_samples"]).all())
        for scenario in result["scenarios"]:
            definitions = pd.read_csv(output / scenario["artifacts_path"] / "feature_definitions.csv")
            cfg = scenario["config"]["features"]
            if not cfg["include_magnetometer"]:
                self.assertNotIn("magnetometry", definitions["family"].tolist())
            if not cfg["include_vedba"]:
                self.assertNotIn("VeDBA", definitions["family"].tolist())

    def test_preprocessed_rates_need_explicit_diagnostic_opt_in(self):
        config = deepcopy(self.config); config["input_stage"] = "preprocessed"
        requested = {**self.minimal, "acquisition_hz": [5, 1]}
        blocked = plan_experiments(self.path, config, requested)
        self.assertFalse(blocked["can_run"])
        self.assertEqual(sum(s["status"] == "invalid" for s in blocked["scenarios"]), 2)
        allowed = plan_experiments(self.path, config, {**requested, "allow_preprocessed_rate_diagnostic": True})
        self.assertTrue(allowed["can_run"])
        for scenario in allowed["scenarios"][1:]:
            self.assertIn("processed_rate", scenario["groups"])
            self.assertTrue(any("does not resolve" in message for message in scenario["warnings"]))

    def test_rate_filters_record_actual_duration_and_invalid_rates_are_visible(self):
        plan = plan_experiments(self.path, self.config, {**self.minimal, "acquisition_hz": [5, 2, 1, 3]})
        self.assertFalse(plan["can_run"])
        cases = {s["id"]: s for s in plan["scenarios"]}
        self.assertEqual(cases["rate-5hz"]["config"]["features"]["smoothing_samples"], 3)
        self.assertEqual(cases["rate-5hz"]["config"]["features"]["smoothing_polyorder"], 1)
        self.assertAlmostEqual(cases["rate-5hz"]["filter_policy"]["actual_filter_seconds"], .6)
        self.assertEqual(cases["rate-1hz"]["config"]["features"]["smoothing_samples"], 1)
        self.assertEqual(cases["rate-3hz"]["status"], "invalid")
        skipped = plan_experiments(self.path, self.config, {**self.minimal, "acquisition_hz": [3], "skip_invalid": True})
        self.assertTrue(skipped["can_run"])
        self.assertEqual(skipped["skipped"][0]["id"], "rate-3hz")

    def test_equivalent_settings_reuse_baseline_and_final_fit_only_once(self):
        config = deepcopy(self.config); config["deployment"]["fit_final"] = True
        plan = plan_experiments(self.path, config, {**self.minimal, "temporal_windows": [1, 1, 2],
            "acquisition_hz": [10], "feature_sets": ["combined"]})
        self.assertTrue(plan["can_run"])
        self.assertEqual(plan["workload"]["runs"], 2)
        self.assertEqual(sum(s["config"]["deployment"]["fit_final"] for s in plan["scenarios"]), 1)
        self.assertGreater(plan["workload"]["reused_requests"], 0)

    def test_browser_integer_settings_reuse_float_scenarios(self):
        # Browser JSON.stringify turns 1.0 into 1; generated variants use float.
        config = deepcopy(self.config)
        config["sampling_hz"] = 10
        config["features"].update(window_seconds=1, stride_seconds=1, target_hz=10,
                                  static_window_seconds=2)
        original = deepcopy(config)
        plan = plan_experiments(self.path, config, {**self.minimal,
            "temporal_windows": [1, 1.0, 2], "acquisition_hz": [10.0]})
        self.assertTrue(plan["can_run"], plan)
        self.assertEqual(plan["workload"]["runs"], 2)
        self.assertEqual([s["id"] for s in plan["scenarios"]], ["baseline", "window-2s"])
        self.assertEqual({a["requested_id"] for a in plan["scenarios"][0]["aliases"]},
                         {"window-1s", "rate-10hz"})
        self.assertEqual(config, original)

    def test_evaluation_key_preserves_boolean_and_literal_string_values(self):
        baseline = deepcopy(self.config)
        baseline["metadata"] = {"nested": [{"animal_id": "001", "flag": True, "value": 2.0}]}
        equivalent = deepcopy(baseline)
        equivalent["metadata"]["nested"][0]["value"] = 2
        self.assertEqual(_evaluation_key(baseline), _evaluation_key(equivalent))
        for field, replacement in [("animal_id", "1"), ("animal_id", 1), ("flag", 1), ("flag", "true")]:
            changed = deepcopy(baseline)
            changed["metadata"]["nested"][0][field] = replacement
            self.assertNotEqual(_evaluation_key(baseline), _evaluation_key(changed))

    def test_temporal_holdout_has_different_inference_target(self):
        config = deepcopy(self.config)
        config["validation"].update(block_seconds=3, gap_seconds=0, n_splits=3)
        plan = plan_experiments(self.path, config, {**self.minimal, "temporal_holdout": True})
        self.assertTrue(plan["can_run"], plan)
        self.assertFalse(plan["comparisons"][0]["paired_eligible"])
        self.assertIn("Different prediction target", plan["comparisons"][0]["comparison_scope"])

    def test_original_row_order_and_raw_ground_truth_define_common_time(self):
        raw = pd.DataFrame({"_row_id": [2, 0, 3, 1], "_animal": ["001"]*4, "_session": ["s"]*4,
            "_segment": [1]*4, "_label": ["A", "A", "A", "B"], "_bout": ["b1", "b1", "b1", "b2"]})
        baseline = {"id": "baseline", "label": "baseline", "config": {"sampling_hz": 10},
                    "folds": [{"fold": 1, "test_group_hash": "same-animal"}]}
        candidate = {**baseline, "id": "short", "label": "short windows"}
        long_predictions = pd.DataFrame({"raw_start_row": [2], "raw_end_row": [1], "window_seconds": [.4],
            "fold": [1], "prediction": ["A"]})
        short_predictions = pd.DataFrame({"raw_start_row": [2, 0, 3, 1], "raw_end_row": [2, 0, 3, 1],
            "window_seconds": [.1]*4, "fold": [1]*4, "prediction": ["A", "A", "A", "B"]})
        left = _project_predictions(raw, long_predictions, baseline)
        right = _project_predictions(raw, short_predictions, candidate)
        comparison = {"id": "baseline-vs-short", "family": "windows", "paired_eligible": True,
                      "comparison_scope": "Matched groups"}
        result = _common_comparison(raw, baseline, candidate, left, right, comparison, "rf", 5, 42)
        scores = {r["side"]: r for r in result["metrics"]}
        self.assertAlmostEqual(scores["baseline"]["accuracy"], .75)
        self.assertAlmostEqual(scores["scenario"]["accuracy"], 1)
        effect = next(r for r in result["paired_effects"] if r["metric"] == "accuracy")
        self.assertAlmostEqual(effect["estimate"], .25)
        self.assertIsNone(effect["lower"])  # One animal cannot provide a cluster interval.
        self.assertEqual(result["support"]["common_samples"], 4)
        with self.assertRaises(ValueError):
            _project_predictions(raw, pd.concat([short_predictions, short_predictions.iloc[[0]]]), candidate)

    def test_confusion_metrics_handle_missing_and_degenerate_classes(self):
        stats = _scores_from_matrices(np.array([[2, 0, 0], [1, 1, 0], [0, 0, 0]]))
        self.assertAlmostEqual(float(stats["accuracy"]), .75)
        self.assertTrue(np.isnan(stats["recall"][2]))
        self.assertTrue(np.isnan(stats["precision"][2]))
        self.assertTrue(np.isnan(stats["f1"][2]))

    def test_invalid_plan_values_are_reported_without_fitting(self):
        for change in [{"acquisition_hz": [float("inf")]}, {"temporal_windows": None}, {"rate_filter_policy": []}]:
            plan = plan_experiments(self.path, self.config, {**self.minimal, **change})
            self.assertFalse(plan["can_run"])
            self.assertTrue(plan["errors"])
            json.dumps(plan, allow_nan=False)

    def test_failed_scenario_retains_completed_and_not_run_statuses(self):
        requested = {**self.minimal, "temporal_windows": [2, 3]}
        planned = plan_experiments(self.path, self.config, requested)
        first = planned["scenarios"][0]
        fake_success = {"status": "completed", "summary": {"input_sha256": planned["source"]["sha256"]},
            "folds": first["folds"], "metrics": {}}
        out = self.root/"failed-campaign"
        with patch("validation_studio.experiments.run_validation", side_effect=[fake_success, RuntimeError("intentional test failure")]):
            with self.assertRaisesRegex(RuntimeError, "intentional"):
                run_campaign(self.path, self.config, requested, out)
        partial = json.loads((out/"campaign_report.json").read_text())
        self.assertEqual(partial["status"], "failed")
        self.assertEqual([s["status"] for s in partial["scenarios"]], ["completed", "failed", "not_run"])

    @unittest.skipUnless(importlib.util.find_spec("optuna"), "Optuna required for actual campaign integration")
    def test_actual_campaign_exports_native_and_common_support_tables(self):
        out = self.root/"campaign"
        calls = []
        result = run_campaign(self.path, self.config, {**self.minimal, "temporal_windows": [1, 2]}, out,
            report_callback=lambda r, c, folder: calls.append(str(folder)))
        self.assertEqual(result["kind"], "campaign")
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["summary"]["scenarios_completed"], 2)
        self.assertEqual(len(calls), 2)
        for name in ["experiment_plan.json", "configuration_matrix.csv", "scenario_metrics.csv", "scenario_class_metrics.csv",
                     "scenario_coverage.csv", "common_support_metrics.csv", "paired_effects.csv", "support_comparisons.csv", "campaign_timings.csv"]:
            self.assertTrue((out/name).is_file(), name)
        coverage = pd.read_csv(out/"support_comparisons.csv")
        self.assertTrue((coverage["common_samples"] <= coverage["baseline_samples"]).all())
        self.assertTrue((coverage["common_samples"] <= coverage["scenario_samples"]).all())
        self.assertTrue(coverage["same_test_groups"].all())
        effects = pd.read_csv(out/"paired_effects.csv")
        self.assertEqual(set(effects["metric"]), {"accuracy", "macro_f1", "mcc", "kappa"})
        self.assertIsNone(result["summary"]["selected_winner"])
        json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()

