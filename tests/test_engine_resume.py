"""Crash recovery must preserve scientific results and refuse mixed evidence."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from validation_studio import engine


class EngineResumeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.path = self.root / "tiny.csv"
        rng = np.random.default_rng(14)
        rows = []
        for animal in ["001", "NA", "deer C"]:
            for sample in range(80):
                row = {"Animal_ID": animal, "timestamp": str(pd.Timestamp("2024-01-01") + pd.Timedelta(seconds=sample / 10)),
                       "Category": "Resting" if sample < 40 else "Foraging"}
                for index, channel in enumerate(["Acc_x", "Acc_y", "Acc_z", "Mag_x", "Mag_y", "Mag_z"]):
                    row[channel] = rng.normal(index + (sample >= 40), .05)
                rows.append(row)
        pd.DataFrame(rows).to_csv(self.path, index=False)
        self.config = engine.default_config()
        self.config["expected_animals"] = 3
        self.config["input_stage"] = "raw"
        self.config["tuning"].update(trials=1, threads=1)
        self.config["validation"].update(inner_splits=2)
        self.config["uncertainty"]["bootstrap_repeats"] = 3
        self.params = patch.object(engine, "_suggest_params", side_effect=lambda trial, name:
            {"n_estimators": 4, "max_depth": 2} if name == "random_forest" else
            {"n_estimators": 4, "max_depth": 2, "learning_rate": .2})
        self.params.start()

    def tearDown(self):
        self.params.stop()
        self.temp.cleanup()

    def interrupt_after_first_fold(self, out):
        def stop(update):
            if update["stage"] == "fold_checkpoint" and update["fold"] == 1:
                raise engine.ValidationCancelled("Synthetic interruption after durable fold")
        with self.assertRaises(engine.ValidationCancelled):
            engine.run_validation(self.path, self.config, out, progress=stop)

    def test_resume_preserves_predictions_metrics_and_skips_completed_fits(self):
        out = self.root / "interrupted"
        self.interrupt_after_first_fold(out)
        with patch.object(engine, "_fit", wraps=engine._fit) as fitted:
            resumed = engine.run_validation(self.path, self.config, out, resume=True)
        # Two remaining folds × two models × (two inner fits + selected fit).
        self.assertEqual(fitted.call_count, 12)
        self.assertEqual(resumed["resume"]["reused_folds"], [1])
        self.assertEqual(resumed["resume"]["computed_folds"], [2, 3])
        reference = self.root / "reference"
        expected = engine.run_validation(self.path, self.config, reference)
        self.assertEqual(resumed["metrics"], expected["metrics"])
        self.assertEqual(resumed["paired_comparisons"], expected["paired_comparisons"])
        self.assertEqual(resumed["folds"], expected["folds"])
        self.assertEqual((out / "split_manifest.csv").read_bytes(), (reference / "split_manifest.csv").read_bytes())
        left = pd.read_csv(out / "predictions_oof.csv", keep_default_na=False)
        right = pd.read_csv(reference / "predictions_oof.csv", keep_default_na=False)
        pd.testing.assert_frame_equal(left, right, check_exact=True)
        self.assertIn("NA", set(left["animal_id"]))
        self.assertFalse(any(".checkpoints" in entry["filename"] for entry in resumed["artifacts"]))
        with patch.object(engine, "_fit", side_effect=AssertionError("A completed fold was fitted again")):
            again = engine.run_validation(self.path, self.config, out, resume=True)
        self.assertEqual(again["resume"]["reused_folds"], [1, 2, 3])
        self.assertEqual(again["metrics"], expected["metrics"])

    def test_partial_fold_is_never_reused(self):
        out = self.root / "half"
        def stop(update):
            if update["stage"] == "tuning" and update.get("model") == "random_forest" and update.get("fold") == 1:
                raise engine.ValidationCancelled("Synthetic interruption before second selected model")
        with self.assertRaises(engine.ValidationCancelled):
            engine.run_validation(self.path, self.config, out, progress=stop)
        self.assertFalse((out / ".checkpoints" / "fold_01").exists())
        with patch.object(engine, "_fit", wraps=engine._fit) as fitted:
            result = engine.run_validation(self.path, self.config, out, resume=True)
        self.assertEqual(fitted.call_count, 18)
        self.assertEqual(result["resume"]["reused_folds"], [])
        self.assertEqual(result["resume"]["computed_folds"], [1, 2, 3])

    def test_changed_data_config_or_software_cannot_reuse_results(self):
        out = self.root / "frozen"
        self.interrupt_after_first_fold(out)
        before = (out / "config.json").read_bytes()
        changed = deepcopy(self.config)
        changed["features"]["include_vedba"] = False
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            engine.run_validation(self.path, changed, out, resume=True)
        self.assertEqual((out / "config.json").read_bytes(), before)
        with patch.object(engine, "_checkpoint_source_fingerprint", return_value={"changed": True}):
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                engine.run_validation(self.path, self.config, out, resume=True)
        raw = pd.read_csv(self.path, keep_default_na=False)
        raw.loc[0, "Acc_x"] += .1
        raw.to_csv(self.path, index=False)
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            engine.run_validation(self.path, self.config, out, resume=True)

    def test_corrupt_checkpoint_stops_before_fitting(self):
        out = self.root / "corrupt"
        self.interrupt_after_first_fold(out)
        with (out / ".checkpoints" / "fold_01" / "xgboost_predictions.csv").open("a") as stream:
            stream.write("corrupt\n")
        with patch.object(engine, "_fit", side_effect=AssertionError("Corruption must be detected before fitting")):
            with self.assertRaisesRegex(ValueError, "checkpoint verification failed"):
                engine.run_validation(self.path, self.config, out, resume=True)

    def test_atomic_checkpoint_publication_ignores_unfinished_pending_folder(self):
        out = self.root / "pending"
        self.interrupt_after_first_fold(out)
        orphan = out / ".checkpoints" / ".pending-fold-02-powerloss"
        orphan.mkdir()
        (orphan / "state.json").write_text('{"unfinished": true}', encoding="utf-8")
        result = engine.run_validation(self.path, self.config, out, resume=True)
        self.assertEqual(result["resume"]["reused_folds"], [1])
        self.assertTrue(orphan.exists())
        self.assertTrue((out / ".checkpoints" / "fold_02" / "manifest.json").is_file())

    def test_legacy_outputs_and_second_writer_are_refused(self):
        legacy = self.root / "legacy"
        legacy.mkdir()
        (legacy / "split_manifest.csv").write_text("old unfinished output\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "no verifiable checkpoint"):
            engine.run_validation(self.path, self.config, legacy, resume=True)
        locked = self.root / "locked"
        with engine._validation_output_lock(locked):
            with self.assertRaisesRegex(ValueError, "Another validation process"):
                engine.run_validation(self.path, self.config, locked)


if __name__ == "__main__":
    unittest.main()
