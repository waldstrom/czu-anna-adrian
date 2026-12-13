"""Unit tests for magnetic-index design and train-only pruning."""
import numpy as np
import pandas as pd

from scripts.magnetometer_trial import (
    _safe_ratio, compact_magnetometer, magnetic_columns,
    prune_correlations, training_sample,
)


def _sample(n=120):
    rng = np.random.default_rng(123)
    data = pd.DataFrame({
        "acc_x__mean": rng.normal(0.2, .1, n),
        "acc_y__mean": rng.normal(-.8, .05, n),
        "acc_z__mean": rng.normal(.1, .04, n),
        "mag_x__mean": rng.normal(.3, .1, n),
        "mag_y__mean": rng.normal(.5, .08, n),
        "mag_z__mean": rng.normal(-.7, .06, n),
        "mag_x__std": rng.uniform(.01, .1, n),
        "mag_y__std": rng.uniform(.01, .1, n),
        "mag_z__std": rng.uniform(.01, .1, n),
    })
    for w in (3, 10, 30):
        data[f"ctx_{w}s__mag_magnitude_mean"] = rng.uniform(.6, 1., n)
        data[f"ctx_{w}s__mag_magnitude_std"] = rng.uniform(.01, .2, n)
        data[f"ctx_{w}s__mag_vector_rms"] = rng.uniform(.02, .3, n)
        data[f"ctx_{w}s__mag_direction_dispersion"] = rng.uniform(0, .3, n)
        data[f"ctx_{w}s__mag_center_angle"] = rng.uniform(0, 30, n)
        data[f"ctx_{w}s__mag_half_angle"] = rng.uniform(0, 50, n)
    return data


def test_magnetometer_subset_excludes_only_original_magnetic_columns():
    assert magnetic_columns(["acc_x__mean", "mag_x__mean", "ctx_3s__mag_center_angle",
                             "ctx_3s__acc_center_angle"]) == [
                                 "mag_x__mean", "ctx_3s__mag_center_angle"]


def test_compact_feature_count_and_values():
    df = compact_magnetometer(_sample())
    assert len([c for c in df if c.startswith("mi_")]) == 23
    assert not any(c.startswith("mag_") or "__mag_" in c for c in df)
    assert np.isfinite(df.to_numpy()).all()


def test_common_orthogonal_rotation_preserves_magnetic_scalars():
    data = _sample(40)
    rotated = data.copy()
    for sensor in ("acc", "mag"):
        rotated[f"{sensor}_x__mean"] = -data[f"{sensor}_y__mean"]
        rotated[f"{sensor}_y__mean"] = data[f"{sensor}_x__mean"]
    rotated["mag_x__std"] = data["mag_y__std"]
    rotated["mag_y__std"] = data["mag_x__std"]
    first, second = compact_magnetometer(data), compact_magnetometer(rotated)
    for name in ("mi_1s__field_mean_vector_norm", "mi_1s__axis_rms",
                 "mi_1s__axis_cv", "mi_1s__gravity_field_cosine"):
        np.testing.assert_allclose(first[name], second[name], atol=1e-12)


def test_correlation_filter_drops_duplicate_and_constant():
    rng = np.random.default_rng(2)
    x = rng.normal(size=500)
    frame = pd.DataFrame({"mi_3s__field_cv": x, "duplicate": 2*x,
                          "independent": rng.normal(size=500),
                          "constant": np.ones(500)})
    labels = np.where(x > 0, "Running", "Resting")
    animals = np.repeat(np.arange(5).astype(str), 100)
    selected, removed = prune_correlations(frame, labels, animals, threshold=.95)
    assert len({"mi_3s__field_cv", "duplicate"} & set(selected)) == 1
    assert "independent" in selected
    assert "constant" in removed


def test_rare_classes_enter_training_correlation_sample():
    animals = np.repeat(["DT1", "DT2"], 200)
    labels = np.array(["Resting"]*198+["Running"]*2+["Resting"]*199+["Running"])
    sample = training_sample(labels, animals, per_animal=20)
    assert set(np.flatnonzero(labels == "Running")) <= set(sample)
    assert set(animals[sample]) == {"DT1", "DT2"}


def test_invalid_ratios_become_missing_not_zero():
    result = _safe_ratio(np.array([1., 1.]), np.array([0., 2.]))
    assert np.isnan(result[0])
    assert result[1] == .5
