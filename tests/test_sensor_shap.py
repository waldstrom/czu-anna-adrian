"""Study model explanations are reproducible, separate from held-out performance."""
from collections import Counter
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from scripts.build_sensor_shap import (
    FAMILIES, MODEL_IDS, PER_ANIMAL, ROOT, SOURCE, evaluation, feature_groups, feature_spec, fingerprint,
    load_model, read, recording_features, sample_plan, scored_seconds, sensor_shares,
)


def _study():
    series = read(ROOT / "paper_series.json")
    hashes = {r["name"]: r["sha256"] for r in read(ROOT / "provenance.json")["source_hashes"]
              if r["name"].endswith(".txt")}
    return series, sample_plan(series, evaluation(), hashes)


def test_matched_sample_is_unique_repeatable_and_balanced():
    series, plan = _study()
    assert len(plan) == 15 and plan == _study()[1]
    sessions = {s["id"]: s for s in series["sessions"]}
    counts = Counter()
    for s in plan:
        assert s["seconds"] == sorted(set(s["seconds"]))
        assert set(s["seconds"]) <= set(scored_seconds(sessions[s["id"]]))
        counts[s["animal"]] += len(s["seconds"])
    assert len(counts) == 7 and set(counts.values()) == {PER_ANIMAL}
    shifted = deepcopy(series["sessions"][0])
    shifted["models"]["motion"]["timeline"][0][0] += 1
    with pytest.raises(ValueError, match="scored grid"):
        scored_seconds(shifted)


@pytest.mark.parametrize("key, expected", [("motion-6", [79, 41, 20]), ("posture-no-mag", [87, 0, 20])])
def test_real_sensor_shares_exclude_bias_and_include_every_output(tmp_path, key, expected):
    series, plan = _study()
    sample = next(s for s in plan if s["id"] == "032_DT1_3")
    session = next(s for s in series["sessions"] if s["id"] == sample["id"])
    model = load_model(key)
    path = SOURCE / (sample["id"] + ".txt")
    args = path, sample, session, {key: model}, tmp_path, "test"
    features = recording_features(*args)[key]
    pd.testing.assert_frame_equal(features, recording_features(*args)[key])
    measured = sensor_shares(model, features)
    assert measured["feature_counts"] == expected
    assert measured["max_margin_error"] < 1e-4
    assert [c["label"] for c in measured["classes"]] == model["classes"]
    matrix = xgb.DMatrix(model["imputer"].transform(features), nthread=2)
    values = model["model"].get_booster().predict(matrix, pred_contribs=True)
    np.testing.assert_allclose(
        [p["mean_abs"] for p in measured["predictors"]],
        np.abs(values[:, :, :-1]).mean(axis=0, dtype=np.float64).T,
    )
    spec = feature_spec(model["config"])
    for index, row in enumerate(measured["classes"]):
        assert row["total"] == pytest.approx(np.abs(values[:, index, :-1]).sum(axis=1).mean())
        for family, group in enumerate([{"acceleration", "posture"}, {"magnetometry"}, {"VeDBA"}]):
            columns = [i for i, f in enumerate(spec) if f["family"] in group]
            raw = np.abs(values[:, index, columns]).sum(axis=1).mean()
            assert row["mean_abs"][family] == pytest.approx(raw)
            assert row["percent"][family] == pytest.approx(100 * raw / row["total"])
        assert sum(row["percent"]) == pytest.approx(100)
    with pytest.raises(ValueError, match="checksum"):
        recording_features(path, dict(sample, sha256="changed"), session, {key: model}, tmp_path, "test")
    with pytest.raises(ValueError, match="feature order"):
        sensor_shares(model, features.iloc[:, ::-1])


def test_published_sensor_shares_match_study_inputs():
    series, plan = _study()
    data = read(ROOT / "sensor_shap.json")
    assert data["input_sha256"] == evaluation()["input_sha256"]
    assert data["run_id"] == series["run_id"]
    assert data["sample_sha256"] == fingerprint(plan) and data["samples"] == plan
    assert data["families"] == FAMILIES and data["windows"] == PER_ANIMAL * 7
    assert set(data["models"]) == set(MODEL_IDS)
    for key, result in data["models"].items():
        metadata = read(ROOT / key / "model.json")
        assert result["sha256"] == metadata["sha256"]
        assert sum(result["feature_counts"]) == len(metadata["feature_names"])
        assert [c["label"] for c in result["classes"]] == series["classes"][key]
        for c in result["classes"]:
            assert min(c["mean_abs"]) >= 0 and sum(c["mean_abs"]) == pytest.approx(c["total"])
            assert sum(c["percent"]) == pytest.approx(100)
            assert c["percent"] == pytest.approx(100 * np.asarray(c["mean_abs"]) / c["total"])
            if "no-mag" in key:
                assert c["percent"][1] == 0


@pytest.mark.parametrize("key", MODEL_IDS)
def test_feature_partitions_recover_the_same_class_contributions(key):
    report = read(ROOT / "sensor_shap.json")
    fit = report["models"][key]
    metadata = read(ROOT / key / "model.json")
    predictors = fit["predictors"]
    assert [p["name"] for p in predictors] == metadata["feature_names"]
    assert len({p["name"] for p in predictors}) == len(predictors)
    assert all(len(p["mean_abs"]) == len(fit["classes"]) and min(p["mean_abs"]) >= 0 for p in predictors)

    # Check the published assignments against the current extractor and generator.
    for entry, predictor in zip(feature_spec(metadata["config"]), predictors, strict=True):
        assert entry["feature"] == predictor["name"]
        assert feature_groups(entry) == {k: predictor[k] for k in ("sensor", "family", "block", "scale")}

    expected = {
        "Acceleration axes": 21, "Local VeDBA": 7, "Acceleration context": 18,
        "VeDBA context": 9, "Magnitude variation": 12, "Dynamic acceleration": 6,
        "Jerk": 6, "Orientation changes": 8, "Periodicity": 4,
    }
    if "no-mag" in key:
        expected.update({"Cross-scale contrasts": 8, "Relative posture": 8})
        assert fit["views"]["block"]["feature_counts"] == [28, 35, 36, 8]
    else:
        expected.update({"Magnetic axes": 21, "Magnetic context": 18, "Cross-scale contrasts": 10})
        assert fit["views"]["block"]["feature_counts"] == [49, 55, 36]
    assert Counter(p["family"] for p in predictors) == expected

    for p in predictors:
        prefix = p["name"].split("__")[0]
        assert p["scale"] == (prefix if prefix.startswith(("motion_", "posture_", "ctx_")) else "local_1s")
        assert ("_minus_" in prefix) == (p["family"] == "Cross-scale contrasts")
    for dimension, view in {**fit["views"], "sensor": dict(fit, names=FAMILIES)}.items():
        names = view["names"]
        assert len(names) == len(set(names)) == len(view["feature_counts"])
        members = [[p for p in predictors if p[dimension] == name] for name in names]
        assert [len(group) for group in members] == view["feature_counts"]
        assert sum(view["feature_counts"]) == len(predictors)
        assert len(view["classes"]) == len(fit["classes"])
        for index, c in enumerate(view["classes"]):
            raw = [sum(p["mean_abs"][index] for p in group) for group in members]
            assert c["label"] == fit["classes"][index]["label"]
            assert c["total"] == pytest.approx(fit["classes"][index]["total"])
            assert c["mean_abs"] == pytest.approx(raw)
            assert c["percent"] == pytest.approx(100 * np.array(raw) / sum(raw))
            assert sum(c["percent"]) == pytest.approx(100)
