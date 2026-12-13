"""Matched clocks, sensors, rotation and support checks for the paper arms."""
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from validation_studio.engine import (_config_errors, _prepare, _verify_feature_isolation,
                                      default_config)
from validation_studio.features import context_description, extract_features, feature_spec


@pytest.fixture
def recorded(tmp_path):
    t = np.arange(600)/10
    raw = pd.DataFrame({
        "animal_id": "A", "session": "R1", "timestamp": pd.to_datetime(t, unit="s", utc=True),
        "label": np.where(t < 15, "Running", np.where(t < 40, "Trotting", "Resting")),
        "acc_x": np.sin(2*np.pi*3*t), "acc_y": np.sin(.55*t), "acc_z": 1.2 + np.sin(.3*t),
        "mag_x": np.sin(t), "mag_y": np.cos(2*t), "mag_z": np.cos(.1*t),
    })
    others = raw.assign(animal_id="B", session="R2", acc_x=1+raw.acc_x)
    path = tmp_path/"recorded.csv"
    pd.concat([raw, others], ignore_index=True).to_csv(path, index=False)
    config = default_config()
    config.update(timestamp_policy="exact_elapsed", expected_animals=2, input_stage="raw",
                  unlabelled_policy="context_only", other_policy="exclude")
    config["columns"].update({c: c for c in raw.columns})
    config["features"].update(multitemporal="context_v1", motion="motion_v1")
    frame, audit = _prepare(path, config)
    assert audit["ok"], audit["errors"]
    return path, config, frame


@pytest.mark.parametrize("width,mag,expected", [(30, True, 158), (10, True, 138),
                                                (30, False, 117), (10, False, 104)])
def test_ablation_keeps_only_matched_columns_and_support(recorded, width, mag, expected):
    path, config, frame = recorded
    config["features"].update(relative_posture=True, raw_gait=True)
    original = extract_features(frame, config)
    config["features"].update(include_magnetometer=mag, context_max_seconds=width)
    if not mag:
        pd.read_csv(path, dtype=str).drop(columns=["mag_x", "mag_y", "mag_z"]).to_csv(path, index=False)
    reduced, audit = _prepare(path, config)
    assert audit["ok"], audit["errors"]
    result = extract_features(reduced, config)
    assert _verify_feature_isolation(reduced, result, config)["passed"]
    assert result.X.shape == (120, expected)
    assert result.X.columns.tolist() == [d["feature"] for d in feature_spec(config)]
    assert f"{expected} candidate columns" in context_description(config)
    pd.testing.assert_frame_equal(result.X, original.X[result.X.columns], check_exact=True)
    pd.testing.assert_series_equal(result.meta.window_start_ns, original.meta.window_start_ns)
    np.testing.assert_array_equal(result.y, original.y)
    if not mag:
        assert all("mag_" not in col for col in result.X)
        assert not any(x["family"] == "magnetometry" for x in feature_spec(config))
        assert "vedba__mean" in result.X
    if width == 10:
        assert all("30s" not in col for col in [*result.X, *result.meta])
        assert "30-second" not in context_description(config)
        assert result.diagnostics["multitemporal"]["context_seconds"] == [3, 10]
        middle = 30
        assert result.meta.support_start_row.iloc[middle] > original.meta.support_start_row.iloc[middle]
        assert result.meta.support_end_row.iloc[middle] < original.meta.support_end_row.iloc[middle]


def test_additions_leave_existing_features_and_labels_unchanged(recorded):
    _, config, frame = recorded
    reference = extract_features(frame, config)
    config["features"].update(relative_posture=True, raw_gait=True)
    combined = extract_features(frame, config)
    pd.testing.assert_frame_equal(reference.meta, combined.meta)
    pd.testing.assert_frame_equal(reference.X, combined.X[reference.X.columns], check_exact=True)
    assert combined.diagnostics["motion"]["additional_feature_count"] == 54
    for flag, count in (("relative_posture", 150), ("raw_gait", 148)):
        single = deepcopy(config)
        single["features"][flag] = False
        single["label_pooling"] = "locomotion"
        pooled = extract_features(frame, single)
        assert len(pooled.X.columns) == count
        assert set(pooled.y) == {"Fast locomotion", "Resting"}
        pd.testing.assert_frame_equal(pooled.X, combined.X[pooled.X.columns], check_exact=True)


def test_new_features_are_rotation_invariant_and_recover_raw_axis_rhythm(recorded):
    _, config, frame = recorded
    config["features"].update(relative_posture=True, raw_gait=True)
    original = extract_features(frame, config)
    extras = [col for col in original.X if col.startswith(("posture_", "gait_"))]
    assert len(extras) == 18
    assert original.X["gait_3s__dominant_frequency"].iloc[30] == pytest.approx(3.)
    assert original.X["gait_3s__upper_band_share"].iloc[30] > .9
    assert original.X["gait_1s__sg_residual_rms"].iloc[30] > .1
    assert original.X["gait_3s__dominant_frequency"].isna().iloc[0]
    xyz = ["acc_x", "acc_y", "acc_z"]
    rotation, _ = np.linalg.qr(np.random.default_rng(42).normal(size=(3, 3)))
    frame[xyz] = frame[xyz].to_numpy() @ rotation
    rotated = extract_features(frame, config)
    np.testing.assert_allclose(original.X[extras], rotated.X[extras], equal_nan=True, atol=1e-9)


def test_gap_and_degenerate_signal_do_not_invent_directions_or_rhythm(recorded):
    _, config, frame = recorded
    config["features"].update(relative_posture=True, raw_gait=True, context_max_seconds=10)
    xyz = ["acc_x", "acc_y", "acc_z"]
    first = frame[frame["_animal"].eq("A") & (frame["_ordinal"] != 300)].copy()
    first.loc[first["_ordinal"] < 300, xyz] = 0.
    before = extract_features(first, config)
    first.loc[first["_ordinal"] > 300, xyz] *= 100
    after = extract_features(first, config)
    left = before.meta.raw_end_row < 300
    pd.testing.assert_frame_equal(before.X[left], after.X[left], check_exact=True)
    assert before.X.loc[left].filter(regex="^posture_|^gait_3s__(dominant|upper)").isna().all().all()
    assert before.meta.support_end_row[left].max() < 300


@pytest.mark.parametrize("flags", [
    {"relative_posture": 1}, {"raw_gait": "false"}, {"context_max_seconds": 12},
    {"relative_posture": True, "motion": "off"},
    {"raw_gait": True, "motion_source": "raw"},
    {"context_max_seconds": 10, "multitemporal": "off", "motion": "off"},
])
def test_incompatible_feature_hypotheses_fail_before_extraction(recorded, flags):
    _, config, frame = recorded
    config["features"].update(flags)
    assert _config_errors(config)
    with pytest.raises(ValueError):
        extract_features(frame, config)
