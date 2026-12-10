"""Import integrity and scientifically meaningful timing-readiness checks."""
from copy import deepcopy
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch
import warnings
import zipfile

import pandas as pd

from validation_studio.study_data import (extract_archive_csv, inspect_archive, profile_csv,
    write_source_audit, write_timestamp_reconstruction_audit)


def rows(counts=(10, 10), animal="032_DT1", bookmark=1, fractional=False):
    result = []
    for second, count in enumerate(counts):
        for sample in range(count):
            stamp = datetime(2024, 8, 12, 19, 19, 18) + timedelta(seconds=second + (sample / 10 if fractional else 0))
            row = {"Animal_ID": animal, "Category": "Resting", "Bookmark number": bookmark,
                   "Date": stamp.strftime("%d/%m/%Y"),
                   "Time hh:mm:ss": stamp.strftime("%H:%M:%S.%f" if fractional else "%H:%M:%S"),
                   "Total secs": stamp.hour * 3600 + stamp.minute * 60 + stamp.second + stamp.microsecond / 1e6,
                   "Acc_x": sample / 100, "Acc_y": -.9, "Acc_z": .1,
                   "Mag_x": .4, "Mag_y": .3, "Mag_z": -.2,
                   "Acc_x sm": .1, "Acc_y sm": -.9, "Acc_z sm": .1, "VeDBA": .05}
            result.append(row)
    return result


class StudyDataTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def csv(self, data, name="data.csv"):
        path = self.root / name
        pd.DataFrame(data).to_csv(path, index=False)
        return path

    def test_zip_import_selects_aggregate_bytes_without_concatenation(self):
        aggregate = b"Animal_ID,Category\n032_DT1,Resting\n168_DT2,Walking\n"
        path = self.root / "study.zip"
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("merge_train_data_ID/", b"")
            archive.writestr("merge_train_data_ID/a.csv", b"Animal_ID,Category\n032_DT1,Resting\n")
            archive.writestr("merge_train_data_ID/XGB_all_logger.csv", aggregate)
        inventory = inspect_archive(path)
        self.assertEqual(inventory["suggested_csv_member"], "merge_train_data_ID/XGB_all_logger.csv")
        output = self.root / "input.csv"
        imported = extract_archive_csv(path, output)
        self.assertEqual(output.read_bytes(), aggregate)
        self.assertEqual(imported["provenance"]["csv_sha256"], hashlib.sha256(aggregate).hexdigest())
        self.assertFalse(imported["provenance"]["concatenation_performed"])
        self.assertFalse(imported["provenance"]["rows_transformed"])
        self.assertNotIn(str(self.root), json.dumps(imported["provenance"]))
        self.assertFalse((self.root / "merge_train_data_ID").exists())
        with self.assertRaises(FileExistsError):
            extract_archive_csv(path, output)

    def test_ambiguous_zip_requires_exact_member(self):
        path = self.root / "two.zip"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("first.csv", "a,b\n1,2\n")
            archive.writestr("second.csv", "a,b\n3,4\n")
        self.assertTrue(inspect_archive(path)["selection_required"])
        with self.assertRaisesRegex(ValueError, "exact CSV"):
            extract_archive_csv(path, self.root / "input.csv")
        with self.assertRaisesRegex(ValueError, "available CSV"):
            extract_archive_csv(path, self.root / "input.csv", member="missing.csv")
        extract_archive_csv(path, self.root / "input.csv", member="second.csv")
        self.assertEqual((self.root / "input.csv").read_text(), "a,b\n3,4\n")

    def test_unsafe_duplicate_and_symlink_archive_members_are_rejected(self):
        for member in ["../outside.csv", "/absolute.csv", "C:/absolute.csv", "folder\\file.csv"]:
            path = self.root / "bad.zip"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr(member, "a,b\n1,2\n")
            with self.assertRaisesRegex(ValueError, "unsafe"):
                inspect_archive(path)
        path = self.root / "symlink.zip"
        with zipfile.ZipFile(path, "w") as archive:
            info = zipfile.ZipInfo("link.csv")
            info.create_system = 3
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            archive.writestr(info, "../outside.csv")
        with self.assertRaisesRegex(ValueError, "symbolic-link"):
            inspect_archive(path)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("same.csv", "a\n1\n")
                archive.writestr("same.csv", "a\n2\n")
        with self.assertRaisesRegex(ValueError, "duplicate member"):
            inspect_archive(path)

    def test_large_decompressed_member_is_not_selected(self):
        path = self.root / "compressed.zip"
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("XGB_all_logger.csv", "a\n" + "0\n" * 3000)
        with patch("validation_studio.study_data.MAX_BYTES", 1024):
            inventory = inspect_archive(path)
            self.assertEqual(inventory["csv_members"], [])
            with self.assertRaises(ValueError):
                extract_archive_csv(path, self.root / "input.csv", member="XGB_all_logger.csv")
        self.assertFalse((self.root / "input.csv").exists())

    def test_uniform_policy_retains_irregular_counts_and_does_not_change_csv(self):
        data = rows((10, 9, 11, 10, 10))
        path = self.csv(data)
        before = path.read_bytes()
        result = profile_csv(path, chunksize=7)
        timing = result["timing"]
        self.assertEqual(result["source"]["rows"], 50)
        self.assertEqual(timing["histogram"], {"9": 1, "10": 3, "11": 1})
        self.assertEqual(timing["interior_source_block_histogram"], {"9": 1, "10": 1, "11": 1})
        self.assertEqual(timing["rows_in_nonexpected_buckets"], 20)
        self.assertEqual(timing["buckets_noncontiguous_in_source"], 0)
        self.assertEqual(timing["total_secs_vs_clock_mismatches"], 0)
        self.assertFalse(timing["total_secs_provides_additional_precision"])
        self.assertFalse(timing["ordered_samples_reconstruction_eligible"])
        self.assertEqual(result["readiness"]["status"], "ready")
        self.assertTrue(result["readiness"]["can_run"])
        self.assertEqual(result["config"]["timestamp_policy"], "uniform_within_second")
        self.assertTrue(timing["uniform_within_second_eligible"])
        self.assertFalse(timing["reconstruction_uses_configured_hz_as_denominator"])
        self.assertEqual(result["row_retention"]["retained_rows"], 50)
        self.assertEqual(result["rows_dropped"], 0)
        self.assertEqual(path.read_bytes(), before)

    def test_complete_seconds_still_need_explicit_reconstruction_confirmation(self):
        result = profile_csv(self.csv(rows((10, 10, 10))), chunksize=9,
                             timestamp_policy="ordered_samples_within_second")
        self.assertTrue(result["timing"]["ordered_samples_reconstruction_eligible"])
        self.assertEqual(result["readiness"]["status"], "needs_confirmation")
        self.assertFalse(result["readiness"]["can_run"])
        self.assertFalse(result["timing"]["timestamps_reconstructed"])
        self.assertEqual(result["config"]["timestamp_policy"], "ordered_samples_within_second")

    def test_exact_and_strict_modes_still_block_irregular_whole_seconds(self):
        path = self.csv(rows((9, 11)))
        for policy in ["exact", "ordered_samples_within_second"]:
            result = profile_csv(path, timestamp_policy=policy)
            self.assertEqual(result["readiness"]["status"], "blocked")
            self.assertFalse(result["readiness"]["can_run"])
        measured = self.csv(rows((10,), fractional=True), "fractional.csv")
        result = profile_csv(measured, timestamp_policy="uniform_within_second")
        self.assertFalse(result["readiness"]["can_run"])

    def test_logger_crosswalk_preserves_source_and_identifies_individuals(self):
        data = rows(animal="032_DT1") + rows(animal="168_DT2") + rows(animal="168_DT5")
        data[0]["Date"] = "12/8/2024"
        result = profile_csv(self.csv(data), chunksize=13)
        crosswalk = result["identity"]["crosswalk"]
        self.assertEqual(result["identity"]["individual_count"], 3)
        self.assertEqual(result["identity"]["logger_count"], 2)
        self.assertEqual(crosswalk[0]["logger_id"], "032")
        self.assertEqual({r["animal_id"] for r in crosswalk if r["logger_id"] == "168"}, {"DT2", "DT5"})
        self.assertEqual(result["config"]["animal_id_policy"], "logger_individual_suffix")
        self.assertEqual(result["config"]["columns"]["acc_x"], "Acc_x")
        self.assertFalse(result["identity"]["identifiers_are_predictors"])
        self.assertEqual(result["timing"]["timestamp_parse_failures"], 0)
        self.assertEqual(result["timing"]["by_source_animal"]["032_DT1"]["dates"], ["2024-08-12"])

    def test_overlap_and_conflicting_labels_remain_visible(self):
        original = rows((10, 10), bookmark=1)
        overlap = deepcopy(rows((10,), bookmark=2))
        for row in overlap:
            row["Category"] = "Walking"
        result = profile_csv(self.csv(original + overlap), chunksize=6)
        self.assertEqual(result["timing"]["histogram"], {"10": 1, "20": 1})
        self.assertEqual(result["timing"]["buckets_multiple_bookmarks"], 1)
        self.assertEqual(result["timing"]["buckets_multiple_labels"], 1)
        self.assertEqual(result["timing"]["buckets_noncontiguous_in_source"], 1)
        self.assertEqual(result["timing"]["source_backwards_steps"], 1)
        self.assertEqual(result["timing"]["within_source_block_histogram"], {"10": 3})
        self.assertEqual(result["source"]["rows"], 30)

    def test_real_fractional_timestamps_are_not_mislabeled_duplicate_seconds(self):
        result = profile_csv(self.csv(rows((10, 10), fractional=True)), chunksize=7)
        self.assertEqual(result["timing"]["histogram"], {"10": 2})
        self.assertEqual(result["timing"]["fractional_timestamp_rows"], 18)
        self.assertEqual(result["timing"]["duplicate_exact_timestamp_buckets"], 0)
        self.assertEqual(result["timing"]["buckets_noncontiguous_in_source"], 0)
        self.assertEqual(result["readiness"]["status"], "ready")
        self.assertTrue(result["readiness"]["can_run"])

    def test_invalid_raw_values_block_even_with_unique_timestamps(self):
        data = rows((10, 10), fractional=True)
        data[2]["Acc_y"] = "inf"
        data[3]["Acc_x"] = ""
        result = profile_csv(self.csv(data))
        self.assertFalse(result["readiness"]["can_run"])
        self.assertEqual(result["sensor_columns"]["numeric_audit"]["Acc_y"]["nonfinite"], 1)
        self.assertEqual(result["sensor_columns"]["numeric_audit"]["Acc_x"]["missing_or_nonnumeric"], 1)

    def test_generic_exact_csv_is_not_reinterpreted_as_the_study(self):
        path = self.csv([{"animal_id": "001", "timestamp": "2024-08-12T12:00:00.100", "label": "Resting", "ax": .1}])
        before = path.read_bytes()
        result = profile_csv(path)
        self.assertFalse(result["recognized"])
        self.assertIsNone(result["config"])
        self.assertTrue(result["readiness"]["can_run"])
        self.assertFalse(result["rows_transformed"])
        self.assertEqual(path.read_bytes(), before)

    def test_complete_source_audit_preserves_rows_labels_and_actual_count_offsets(self):
        data = rows((3, 5), bookmark=1)
        # Return to the earlier displayed second with another annotation label.
        overlapping = deepcopy(rows((3,), bookmark=2))
        for row in overlapping:
            row["Category"] = "Walking"
        path = self.csv(data + overlapping)
        before = path.read_bytes()
        profile = profile_csv(path, chunksize=4)
        output = self.root / "source-audit"
        result = write_source_audit(path, output, profile)
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual({row["filename"] for row in result["files"]}, {
            "timestamp_row_audit.csv", "repeated_sensor_rows.csv", "source_blocks.csv",
            "overlapping_source_blocks.csv", "timestamp_reconstruction_audit.json"})
        table = pd.read_csv(output / "timestamp_row_audit.csv", dtype={"source_animal_id":str})
        self.assertEqual(len(table), len(data) + len(overlapping))
        self.assertEqual(table.source_csv_line_start.tolist(), list(range(2,13)))
        self.assertEqual(table.source_csv_line_end.tolist(), list(range(2,13)))
        self.assertEqual(table.label.tolist(), [row["Category"] for row in data+overlapping])
        first_second = table.loc[table.bucket_actual_row_count == 6]
        self.assertEqual(first_second.bucket_original_order_rank.tolist(), list(range(6)))
        self.assertEqual(first_second.assigned_offset_nanoseconds.tolist(), [i*1_000_000_000//6 for i in range(6)])
        self.assertEqual(result["summary"]["dropped_rows"], 0)
        self.assertEqual(result["summary"]["labels_changed"], 0)
        self.assertEqual(result["summary"]["repeated_raw_key_groups"], 3)
        self.assertEqual(result["summary"]["repeated_raw_key_groups_cross_label"], 3)
        overlap = pd.read_csv(output / "overlapping_source_blocks.csv")
        self.assertEqual(len(overlap), 1)
        self.assertEqual(json.loads(overlap.source_csv_line_ranges.iloc[0]), [[2,4],[10,12]])
        persisted = json.loads((output / "timestamp_reconstruction_audit.json").read_text())
        self.assertEqual(persisted, result["summary"])
        self.assertEqual(len(persisted["files"]), 4)
        json.dumps(result, allow_nan=False)

    def test_audit_records_exact_physical_lines_with_multiline_csv_fields(self):
        data = rows((3,))
        data[0]["Category"] = "Resting\ncontinued label"
        path = self.csv(data)
        out = self.root / "multiline-audit"
        result = write_source_audit(path, out, profile_csv(path))
        table = pd.read_csv(out / "timestamp_row_audit.csv")
        self.assertEqual(table.source_csv_line_start.tolist(), [2,4,5])
        self.assertEqual(table.source_csv_line_end.tolist(), [3,4,5])
        self.assertTrue(result["summary"]["line_numbering"]["physical_lines_verified"])
        self.assertIn("csv.reader.line_num", result["summary"]["line_numbering"]["method"])
        self.assertEqual(table.assigned_offset_nanoseconds.tolist(), [0,333333333,666666666])

    def test_repeat_audit_uses_original_magnetometer_even_when_model_omits_it(self):
        data = rows((3,))
        for i,row in enumerate(data):
            row["Acc_x"] = .1
            row["Mag_x"] = i / 10
        path = self.csv(data)
        profile = profile_csv(path)
        config = deepcopy(profile["config"])
        # An acceleration-only configuration can leave the inactive mapping empty.
        for axis in ["mag_x","mag_y","mag_z"]:
            config["columns"][axis] = None
        timestamp = pd.Timestamp("2024-08-12T19:19:18Z")
        frame = pd.DataFrame({"_row_id":[0,1,2],"_animal":["DT1"]*3,"_source_animal":["032_DT1"]*3,
            "_session":["recording|logger:032"]*3,"_source_timestamp":[timestamp]*3,
            "_source_second_ns":[timestamp.value]*3,"_source_bucket":[0]*3,"_bucket_rank":[0,1,2],
            "_bucket_count":[3]*3,"_timestamp":[timestamp+pd.Timedelta(i*1_000_000_000//3, unit="ns") for i in range(3)],
            "_label":["Resting"]*3,"acc_x":[.1]*3,"acc_y":[-.9]*3,"acc_z":[.1]*3})
        original_columns = list(frame.columns)
        result = write_timestamp_reconstruction_audit(frame, self.root/"no-mag-audit", config, source_path=path)
        self.assertEqual(len(result["summary"]["repeat_detection_axes"]), 6)
        self.assertEqual(result["summary"]["repeated_raw_key_groups"], 0)
        self.assertEqual(list(frame.columns), original_columns)

    def test_uniform_audit_groups_by_true_session_not_bookmark(self):
        data = rows((3,),bookmark=1)+rows((3,),bookmark=2)
        path = self.csv(data)
        result=write_source_audit(path,self.root/"bookmark-audit",profile_csv(path))
        table=pd.read_csv(self.root/"bookmark-audit/timestamp_row_audit.csv")
        self.assertEqual(table.bucket_actual_row_count.tolist(),[6]*6)
        self.assertEqual(result["summary"]["exact_repeated_source_sequence_groups"],1)
        self.assertEqual(result["summary"]["blocks_in_exact_repeated_source_sequences"],2)
        # An ordinary physical-session distinction must instead separate buckets.
        data=rows((3,))+rows((3,))
        for index,row in enumerate(data): row["deployment"]="A" if index<3 else "B"
        path=self.csv(data,"two-sessions.csv")
        profile=profile_csv(path)
        profile["config"]["columns"]["session"]="deployment"
        result=write_source_audit(path,self.root/"session-audit",profile)
        table=pd.read_csv(self.root/"session-audit/timestamp_row_audit.csv")
        self.assertEqual(table.bucket_actual_row_count.tolist(),[3]*6)
        self.assertEqual(result["summary"]["repeated_raw_key_groups"],0)

    def test_unknown_schema_source_audit_does_nothing(self):
        path=self.csv([{"id":"001","timestamp":"2024-08-12T12:00:00.100","acc":.2}])
        result=write_source_audit(path,self.root/"not-created")
        self.assertEqual(result["files"],[])
        self.assertFalse((self.root/"not-created").exists())

    def test_measured_fractional_source_audit_preserves_exact_times(self):
        path=self.csv(rows((3,),fractional=True))
        profile=profile_csv(path)
        self.assertEqual(profile["config"]["timestamp_policy"],"exact")
        result=write_source_audit(path,self.root/"measured-audit",profile)
        table=pd.read_csv(self.root/"measured-audit/timestamp_row_audit.csv")
        self.assertEqual(table.assigned_offset_nanoseconds.tolist(),[0,0,0])
        self.assertEqual(table.original_timestamp.tolist(),table.derived_timestamp.tolist())
        self.assertFalse(result["summary"]["approximate_timestamps"])
        self.assertFalse(result["summary"]["denominator_is_actual_bucket_count"])
        self.assertIn("preserved unchanged",result["summary"]["formula"])


if __name__ == "__main__":
    unittest.main()
