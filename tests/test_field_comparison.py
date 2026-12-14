"""Dynamic scores must agree with saved held-out predictions and report exclusions."""
import csv
import json

import pandas as pd
import pytest

from validation_studio import field_activity, metrics
from validation_studio.field_comparison import compare, export_comparison

CLASSES = ["Rest", "Move", "Run, fast"]


def _append(store, animal, session, values):
    rows = []
    for t, observed, prediction, confidence, status in values:
        start = pd.Timestamp("2026-01-01 00:00:00.123456789") + pd.Timedelta(seconds=t)
        rows.append(dict(animal_id=animal, session=session, start=start.isoformat(),
                         end=(start + pd.Timedelta(seconds=1)).isoformat(), samples=10,
                         observed=observed, observation_status=status, confidence=confidence,
                         prediction=prediction, label=prediction if confidence >= .8 else "Uncertain"))
    store.append(pd.DataFrame(rows))


@pytest.fixture
def study(tmp_path):
    with field_activity.ActivityStore(tmp_path) as store:
        _append(store, "01", "a", [
            (0, "Rest", "Rest", .9, "matched"), (1, "Rest", "Move", .5, "matched"),
            (2, "", "Move", .2, "gap"), (3, "", "Move", .1, "mixed"),
            (4, "Walk?", "Rest", .95, "unknown"), (5, "Move", "Rest", .6, "matched"),
            (6, "Move", "Move", 1., "matched"),
        ])
        _append(store, "02", "a", [
            (0, "Rest", "Run, fast", .6, "matched"), (1, "Rest", "Rest", .7, "matched"),
            (3, "Move", "Move", .1, "matched"),
        ])
        _append(store, "01", "b", [
            (0, "Rest", "Rest", .3, "matched"), (1, "", "Rest", .9, "gap"),
        ])
    return tmp_path


def _session(job):
    return next(s["id"] for s in field_activity.overview(job)["sessions"]
                if s["animal"] == "01" and s["session"] == "a")


def test_matches_holdout_metrics_and_ignores_display_threshold(study):
    scores = compare(study, CLASSES)
    observed = ["Rest", "Rest", "Move", "Move", "Rest", "Rest", "Move", "Rest"]
    predicted = ["Rest", "Move", "Rest", "Move", "Run, fast", "Rest", "Move", "Rest"]
    reference = metrics.evaluate(observed, predicted, None, CLASSES)
    assert scores["accuracy"] == reference["accuracy"] == 5 / 8
    assert scores["macro_f1"] == pytest.approx(reference["macro_f1"])
    assert scores["confusion"] == reference["confusion_matrix"]["matrix"]
    for row, expected in zip(scores["per_class"], reference["per_class"]):
        assert all(value == expected[key] for key, value in row.items())
    assert scores["per_class"][2]["f1"] is None
    assert scores["per_class"][2]["predicted_support"] == 1
    assert scores["windows"] == 12
    assert scores["matched"] == scores["scored"] == 8
    assert scores["gap"] == 2
    assert scores["mixed"] == scores["unknown"] == 1
    assert scores["unknown_labels"] == {"Walk?": 1}
    assert scores["coverage"] == 8 / 12
    assert [row["scored"] for row in scores["animals"]] == [5, 3]
    for animal in scores["animals"]:
        selection = compare(study, CLASSES, animal=animal["animal_id"])
        assert selection["animals"] == [animal]
        assert all(selection[key] == value for key, value in animal.items() if key != "animal_id")
    assert compare(study, CLASSES, animal="02")["unknown_labels"] == {}


def test_threshold_filters_only_compatible_predictions_and_includes_cutoff(study):
    scores = compare(study, CLASSES, session=_session(study), threshold=.6)
    assert scores["matched"] == 4
    assert scores["abstained"] == 1
    assert scores["scored"] == 3
    assert scores["coverage"] == 3 / 7
    assert scores["accuracy"] == 2 / 3
    assert scores["confusion"] == [[1, 0, 0], [1, 1, 0], [0, 0, 0]]
    assert scores["scope"]["session"] == _session(study)
    none = compare(study, CLASSES, animal="02", threshold=1)
    assert none["abstained"] == none["matched"] == 3
    assert none["coverage"] == 0
    assert none["accuracy"] is none["macro_f1"] is None


def test_visible_seconds_include_only_overlapping_windows_without_filling_gaps(study):
    sid = _session(study)
    scores = compare(study, CLASSES, session=sid, start=.5, stop=2)
    assert scores["scored"] == scores["windows"] == 2
    assert scores["accuracy"] == .5
    assert scores["macro_f1"] == 2 / 3
    assert scores["unknown_labels"] == {}
    gaps = compare(study, CLASSES, session=sid, start=2, stop=5)
    assert gaps["windows"] == 3
    assert gaps["matched"] == gaps["scored"] == 0
    assert gaps["unknown_labels"] == {"Walk?": 1}
    assert gaps["macro_f1"] is gaps["accuracy"] is None
    second = next(s for s in field_activity.overview(study)["sessions"] if s["animal"] == "02")
    empty = compare(study, CLASSES, session=second["id"], start=2, stop=3)
    assert empty["windows"] == 0
    assert empty["coverage"] is empty["accuracy"] is None


def test_unknown_label_preview_bounded_during_live_run(tmp_path):
    with field_activity.ActivityStore(tmp_path) as store:
        _append(store, "01", "a", [(i, f"other {i}", "Rest", .9, "unknown") for i in range(50)])
        _append(store, "01", "b", [(i, "unmapped", "Move", .8, "unknown") for i in range(3)])
        scores = compare(tmp_path, CLASSES)
        assert scores["unknown"] == 53
        assert len(scores["unknown_labels"]) == 20
        assert scores["unknown_labels"]["unmapped"] == 3
        assert scores["accuracy"] is None


def test_export_tables_round_trip_labels_and_undefined_scores(study):
    scores = compare(study, CLASSES, threshold=.5)
    export_comparison(study, scores)
    assert json.loads((study / "comparison.json").read_text()) == scores
    with (study / "confusion.csv").open(newline="") as stream:
        rows = list(csv.reader(stream))
    assert rows[0] == ["observed", *CLASSES]
    assert [r[0] for r in rows[1:]] == CLASSES
    assert [list(map(int, r[1:])) for r in rows[1:]] == scores["confusion"]
    with (study / "class_scores.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [r["label"] for r in rows] == CLASSES
    assert rows[2]["f1"] == ""


@pytest.mark.parametrize("scope", [
    dict(animal="missing"), dict(session=9999), dict(threshold=-.1), dict(threshold=float("nan")),
    dict(start=1), dict(start=-1), dict(stop=3), dict(stop=float("inf")), dict(start=2, stop=1),
])
def test_invalid_selection(study, scope):
    with pytest.raises(ValueError):
        compare(study, CLASSES, **scope)
    with pytest.raises(ValueError, match="different animal"):
        compare(study, CLASSES, animal="02", session=_session(study))
