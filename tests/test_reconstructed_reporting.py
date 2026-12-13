"""Assumed clocks must remain explicit in exported text and figure labels."""
from copy import deepcopy
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from validation_studio.engine import default_config
from validation_studio.publication import _source_figures, _support_outputs, _retained_coverage, _author_outputs
from validation_studio.reporting import add_review_outputs


class CapturedBundle:
    def __init__(self, folder):
        self.base = Path(folder)
        self.figures = {}
        self.tables = {}

    def figure(self, identifier, title, figure, caption, **kwargs):
        self.figures[identifier] = {"caption": caption,
            "xlabels": [axis.get_xlabel() for axis in figure.axes],
            "ylabels": [axis.get_ylabel() for axis in figure.axes]}
        plt.close(figure)

    def pending_figure(self, identifier, title, reason, **kwargs):
        self.figures[identifier] = {"pending": reason}

    def table(self, identifier, title, records, caption, **kwargs):
        self.tables[identifier] = {"caption": caption, "records": records}


def configuration():
    config = default_config()
    config["timestamp_policy"] = "uniform_within_second"
    config["models"] = ["random_forest"]
    return config


def test_reconstructed_clock_is_visible_in_source_and_coverage_figures(tmp_path):
    config = configuration()
    excerpt = pd.DataFrame({"animal_id": ["001"]*8, "session_id": ["recording"]*8,
        "timestamp": pd.date_range("2024-01-01", periods=8, freq="250ms", tz="UTC").astype(str),
        "behavior": ["A"]*4+["B"]*4, "acc_x": range(8), "acc_y": range(8), "acc_z": range(8)})
    excerpt.to_csv(tmp_path/"sensor_excerpt.csv", index=False)
    audit = {"config": config, "summary": {"timestamp_policy": "uniform_within_second", "labelled_hours": 2/3600, "modelling_hours": 2/3600},
        "animals": [{"animal_id": "001", "seconds": 2}],
        "coverage": [{"animal_id": "001", "label": label, "seconds": 1, "samples": 4, "bouts": 1} for label in ["A","B"]],
        "classes": [{"label": label, "seconds": 1, "samples": 4, "animals": 1, "bouts": 1} for label in ["A","B"]]}
    predictions = pd.DataFrame({"model": ["random_forest"]*2, "animal_id": ["001"]*2, "window_seconds": [1,1]})
    bundle = CapturedBundle(tmp_path)
    _source_figures(bundle, {}, config)
    _support_outputs(bundle, audit, [], [], predictions)
    _retained_coverage(bundle, audit, predictions, [])
    _author_outputs(bundle, {}, audit, config)
    assert "t+rank/n" in bundle.figures["F02"]["caption"]
    assert "not measured acquisition timing" in bundle.figures["F02"]["caption"]
    assert "Reconstructed elapsed time (s)" in bundle.figures["F02"]["xlabels"]
    assert "Reconstructed label duration (h)" in bundle.figures["S02"]["ylabels"]
    assert "Reconstructed labeled hours" in bundle.figures["S03"]["xlabels"]
    for identifier in ["S01", "S02", "S03", "S11"]:
        caption = bundle.figures[identifier]["caption"]
        assert "1/n-second" in caption
        assert "not measured" in caption
    for identifier in ["ST01b", "ST04", "ST20"]:
        assert "1/n-second" in bundle.tables[identifier]["caption"]


def test_exported_methods_draft_does_not_promote_nominal_hz_to_measured_rate(tmp_path):
    config = configuration()
    result = {"summary": {"row_count": 80, "animal_count": 7, "input_sha256": "f"*64, "outer_folds": 7},
        "models": {"random_forest": {"pooled": {"n_windows": 8, "accuracy": .75, "macro_f1": .7}}},
        "artifacts": []}
    (tmp_path/"timestamp_reconstruction_audit.json").write_text(json.dumps({"policy":"uniform_within_second"}))
    add_review_outputs(deepcopy(result), config, tmp_path, demo=True)
    text = (tmp_path/"methods_results_draft.md").read_text()
    assert "t + rank/n" in text
    assert "Repeated and overlapping records and their existing labels were retained" in text
    assert "nominal acquisition/target settings" in text
    assert "variable actual sample counts" in text
    assert "not a measured retained frequency" in text
    assert "retained samples were processed at 10.0 Hz" not in text
    readiness = json.loads((tmp_path/"reviewer_readiness.json").read_text())
    item = next(value for value in readiness["items"] if value["number"] == 7)
    assert "does not establish measured fixed-rate acquisition" in item["remaining"]
    assert "timestamp_reconstruction_audit.json" in item["evidence"]


def test_disabled_processing_is_not_described_as_performed(tmp_path):
    config = configuration()
    config["features"].update(include_magnetometer=False, include_vedba=False,
        include_pose=False, smoothing_samples=1, smoothing_polyorder=0)
    result = {"summary": {"row_count": 80, "animal_count": 7, "input_sha256": "f"*64, "outer_folds": 7},
        "models": {}, "artifacts": []}
    add_review_outputs(result, config, tmp_path, demo=True)
    text = (tmp_path/"methods_results_draft.md").read_text()
    assert "Savitzky–Golay filtering was disabled" in text
    assert "Any enabled sample-index Savitzky–Golay filtering" in text
    assert "any centered static estimate" in text
    assert "No static-acceleration estimate was needed" in text
    assert "VeDBA was neither computed nor included" in text
    assert "Savitzky–Golay filtering used" not in text


def test_multitemporal_methods_separate_target_duration_and_context_support(tmp_path):
    config = configuration()
    config["features"]["multitemporal"] = "context_v1"
    result = {"summary": {"row_count": 80, "animal_count": 7, "input_sha256": "f"*64, "outer_folds": 7},
        "models": {}, "artifacts": []}
    add_review_outputs(result, config, tmp_path, demo=True)
    text = (tmp_path/"methods_results_draft.md").read_text()
    for phrase in ["Target windows spanned 1.0 s", "49 local", "55 sensor-context", "104 candidate",
                   "3-, 10- and 30-second", "Only the new context summaries were duration weighted",
                   "offline classification", "unchanged Other policy", "not the full predictor-support duration"]:
        assert phrase in text
