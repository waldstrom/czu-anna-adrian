"""Check the independent label track at the sensor clock and across gaps."""
import numpy as np
import pandas as pd
import pytest

from validation_studio.field_engine import _config, _rows, run_field
from validation_studio.field_observations import attach_observations
from validation_studio.recording_parts import bridge_samples
from validation_studio.recordings import load_recording

EPOCH = pd.Timestamp("2026-04-01T22:18:09.101000017")
SECOND = 1_000_000_000


def windows(n, animal="A", session="collar"):
    times = pd.date_range(EPOCH, periods=n + 1, freq="1s").astype(str)
    return pd.DataFrame(dict(animal_id=animal, session=session, start=times[:-1], end=times[1:],
                             prediction="Walk", confidence=.6, label="Uncertain"))


def samples(labels, animal="A", session="collar", freq="100ms"):
    return pd.DataFrame(dict(animal_id=animal, session=session, label=labels, acc_x=0., acc_y=0., acc_z=1.,
                             timestamp=pd.date_range(EPOCH, periods=len(labels), freq=freq)))


def compare(frame, predictions, classes=("Walk", "Rest"), **kwargs):
    rows = _rows(frame, _config(None, False, 1), inference=True)
    assert rows["_label"].eq("Predict").all()
    return attach_observations(predictions, rows, frame, list(classes), **kwargs)


def test_annotation_gaps_take_precedence_and_do_not_change_predictions():
    frame = samples(["Walk"] * 100)
    frame.loc[[2, 10, 20, 30, 40, 50, 60], "label"] = [None, "", " 0.0", "oTher", "Not labelled", "Unlabelled", " "]
    frame.loc[3, "label"] = "Rest"
    frame.loc[75, "label"] = "Rest"
    frame.loc[80:89, "label"] = "Explore"
    frame.loc[97, "label"] = " walk "
    pred = windows(10)
    original = pred.copy()
    result = compare(frame, pred)
    assert list(result.observation_status) == ["gap"] * 7 + ["mixed", "unknown", "matched"]
    assert list(result.observed) == [""] * 8 + ["Explore", "Walk"]
    pd.testing.assert_frame_equal(pred, original)
    pd.testing.assert_frame_equal(result[original.columns], original)
    no_labels = compare(frame.drop(columns="label"), pred)
    assert no_labels.observation_status.eq("gap").all() and no_labels.observed.eq("").all()


def test_changing_observations_leaves_features_probabilities_and_bouts_unchanged(tmp_path):
    frame = samples(["Running"] * 10 + ["Trotting"] * 15 + ["Walking"] * 15 + ["Novel"] * 10)
    frame[["acc_x", "acc_y", "acc_z"]] = np.random.default_rng(43).normal(size=(len(frame), 3))
    frame.loc[32, "label"] = ""
    for folder, data in [("observed", frame), ("blind", frame.drop(columns="label"))]:
        run_field(data, tmp_path / folder, model_dir="posture-no-mag-6", device="cpu")
    for name in ("predictions.csv", "features.csv.gz", "bouts.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "observed" / name),
                                      pd.read_csv(tmp_path / "blind" / name))
    output = pd.read_csv(tmp_path / "observed" / "observed_predictions.csv", keep_default_na=False)
    assert output.observation_status.tolist() == ["matched", "matched", "mixed", "gap", "unknown"]
    assert output.observed.tolist() == ["Fast locomotion", "Fast locomotion", "", "", "Novel"]


def test_jittered_sample_touches_two_seconds_even_across_internal_cut():
    # The sample at +960 ms is active until +1056 ms. Its annotation
    # overlaps both seconds, including a batch whose core starts at +1 s.
    frame = samples(["Walk"] * 43, freq="96ms")
    frame.loc[10, "label"] = ""
    all_windows = windows(4)
    full = compare(frame, all_windows)
    assert full.observation_status.tolist() == ["gap", "gap", "matched", "matched"]
    second_batch = compare(frame.iloc[5:], all_windows.iloc[1:])
    pd.testing.assert_frame_equal(second_batch, full.iloc[1:])


def test_same_clock_different_animals_sessions_and_unordered_rows():
    frame = pd.concat([samples(["Walk"] * 10), samples(["Rest"] * 10, animal="B"),
                       samples(["unknown"] * 10, session="other")]).sample(frac=1, random_state=7)
    pred = pd.concat([windows(1, session="other"), windows(1, animal="C"), windows(1, animal="B"), windows(1)])
    result = compare(frame, pred)
    assert list(result.observed) == ["unknown", "", "Rest", "Walk"]
    assert list(result.observation_status) == ["unknown", "gap", "matched", "matched"]


def test_pool_only_after_dropping_transitions_and_only_for_pooled_models():
    frame = samples(["Running"] * 10 + ["trotting"] * 15 + ["Running"] * 5)
    pooled = compare(frame, windows(3), ["Fast locomotion", "Rest"], paper=True)
    assert pooled.observed.tolist() == ["Fast locomotion", "Fast locomotion", ""]
    assert pooled.observation_status.tolist() == ["matched", "matched", "mixed"]
    local = compare(frame, windows(3), ["Fast locomotion", "Rest"])
    assert local.observation_status.tolist() == ["unknown", "unknown", "mixed"]
    distinct = compare(frame, windows(3), ["Running", "Trotting"])
    assert distinct.observed.tolist() == ["Running", "Trotting", ""]


def test_external_intervals_exact_boundaries_unordered_and_one_nanosecond_gap():
    labels = pd.DataFrame({"label": ["REST", "Rest", "rest", "Walk", "Rest"]})
    rows = pd.DataFrame({"_animal": "A", "_session": "collar", "_row_id": np.arange(5),
                         "_time_ns": EPOCH.value + np.array([0, SECOND // 2, SECOND + 1,
                                                            2 * SECOND, 3 * SECOND - 1]),
                         "_sample_end_ns": EPOCH.value + np.array([SECOND // 2, SECOND,
                                                                   2 * SECOND, 3 * SECOND - 1, 4 * SECOND])})
    pred = windows(5)
    result = attach_observations(pred, rows.iloc[::-1], labels, ["Rest", "Walk"])
    assert result.observation_status.tolist() == ["matched", "gap", "mixed", "matched", "gap"]
    assert result.observed.tolist() == ["Rest", "", "", "Rest", ""]
    rows.loc[1, "_time_ns"] -= 1
    with pytest.raises(ValueError, match="Overlapping"):
        attach_observations(pred, rows, labels, ["Rest", "Walk"])


def test_downsampling_does_not_hide_subgrid_gaps_or_transitions(tmp_path):
    path = tmp_path / "recording.csv"
    frame = samples(["Walk"] * 80, freq="50ms")
    frame.loc[[3, 23, 43], "label"] = ["", "Rest", "Other"]
    frame.to_csv(path, index=False)
    data, info = load_recording(path)
    assert info["resampled"] and info["labelled_rows"] == 37
    assert data.index[data.label_mixed].tolist() == [11]
    result = compare(data, windows(4, session="collar-1"))
    assert result.observation_status.tolist() == ["gap", "mixed", "gap", "matched"]


def test_upsampling_and_internal_parts_do_not_anticipate_future_observations(tmp_path):
    path = tmp_path / "recording.csv"
    frame = samples(["", "Walk", "Rest", "Rest"], freq="500ms")
    frame.to_csv(path, index=False)
    data, _ = load_recording(path)
    assert data.label.tolist() == [""] * 5 + ["Walk"] * 5 + ["Rest"] * 6
    info = dict(rate_hz=2)
    for start in (0, 1):
        bridge = bridge_samples(frame.iloc[:start + 1], frame.iloc[start + 1:], info, info)
        assert bridge.label.tolist() == [frame.label.iat[start]] * 4


@pytest.mark.parametrize("previous", ["", "Rest"])
def test_local_training_and_inference_require_complete_label_intervals(tmp_path, previous):
    # At 10.42 Hz the previous observation ends 56 ms into the second
    # window. No fully observed target can be assigned to that window.
    frame = samples([previous] * 11 + ["Walk"] * 39 + ["Rest"] * 50, freq="96ms")
    fit = run_field(frame, tmp_path / "fit", mode="training", device="cpu", loao=False, rounds=2)
    run_field(frame, tmp_path / "test", device="cpu", model_dir=tmp_path / "fit")
    training = pd.read_csv(tmp_path / "fit/features.csv.gz")
    paired = pd.read_csv(tmp_path / "test/observed_predictions.csv")
    expected = paired[paired.observation_status == "matched"]
    assert fit["windows"] == len(expected)
    assert training.start.tolist() == expected.start.tolist()
    assert paired.observation_status.iat[1] == ("mixed" if previous else "gap")
