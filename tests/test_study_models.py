"""The study can be audited offline without the original Apollo workspace."""
import json

import numpy as np
import pandas as pd
import pytest

from validation_studio.engine import _predict
from validation_studio.metrics import basic_scores
from validation_studio.study_models import MODEL_IDS, ROOT, _load, evaluation, load_model


@pytest.mark.parametrize("key,width,expected", [
    ("motion-6", 140, .9735617), ("motion", 140, .9565480),
    ("posture-no-mag-6", 107, .9288305), ("posture-no-mag", 107, .9320806)])
def test_native_cpu_asset(key, width, expected):
    model = load_model(key)
    entry = next(m for m in evaluation()["models"] if m["id"] == key)
    assert entry["mag"] == (width == 140)
    assert model["input_sha256"] == evaluation()["input_sha256"]
    assert model["classes"] == [c["label"] for c in entry["classes"]]
    assert len(model["feature_names"]) == len(entry["importance"]) == width
    assert model["purpose"].startswith("deployment fit")
    x = pd.DataFrame([model["medians"], [np.nan] * width], columns=model["feature_names"])
    calls, p = _predict(model, x, model["classes"])
    assert calls.tolist() == ["Resting", "Resting"]
    np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-6)
    np.testing.assert_allclose(p[:, model["classes"].index("Resting")], expected, atol=1e-6)


def test_reject_unknown_and_corrupt_assets(tmp_path):
    with pytest.raises(ValueError, match="bundled study model"):
        load_model("../file")
    key = MODEL_IDS[0]
    (tmp_path / "model.json").write_bytes((ROOT / key / "model.json").read_bytes())
    (tmp_path / "model.ubj").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="inconsistent"):
        _load(tmp_path, key)


def test_metrics_are_consistent_across_all_twenty_arms():
    study = evaluation()
    assert study["folds"] == 140 == study["animals"] * len(study["models"])
    assert {m["id"] for m in study["models"] if m["packaged"]} == set(MODEL_IDS)
    table = pd.read_csv(ROOT / "overall.csv").set_index("id")
    for m in study["models"]:
        matrix = np.array(m["confusion"])
        assert matrix.sum() == study["windows"] == sum(a["windows"] for a in m["animals"])
        assert matrix.trace() / matrix.sum() == pytest.approx(m["accuracy"])
        assert m["accuracy"] == pytest.approx(table.loc[m["id"], "accuracy"])
        f1 = np.diag(matrix) * 2 / (matrix.sum(0) + matrix.sum(1))
        assert f1.mean() == pytest.approx(m["macro_f1"])
        assert m["animal_macro_f1"] == pytest.approx(np.mean([a["macro_f1"] for a in m["animals"]]))
        for i, c in enumerate(m["classes"]):
            assert c["f1"] == pytest.approx(f1[i])
            assert c["support"] == matrix[i].sum()
            recall, precision = np.array(c["pr"]).T
            assert (np.diff(recall) >= 0).all()
            assert (recall[0], recall[-1]) == (0, 1)
            assert 0 <= precision.min() <= precision.max() <= 1
            assert precision[-1] == pytest.approx(c["support"] / matrix.sum(), abs=1e-6)


def test_paper_example_uses_original_clock_and_labels():
    data = pd.read_csv(ROOT / "paper_example.csv")
    study = json.loads((ROOT / "motion-6" / "model.json").read_text())
    labels = np.array(study["classes"])
    probabilities = data[[f"probability_{i}" for i in range(len(labels))]].to_numpy()
    assert (labels[probabilities.argmax(axis=1)] == data.prediction).all()
    assert (data.elapsed_seconds.diff().dropna() >= 1).all()
    assert len(data) == 2376
    assert basic_scores(data.label, data.prediction) == pytest.approx(
        dict(accuracy=.4292929292929293, macro_f1=.6284430561003838))


def test_sampling_replay_covers_all_held_out_animals():
    replay = pd.read_csv(ROOT / "sampling.csv")
    assert set(replay.model_id) == set(MODEL_IDS)
    assert (replay.native_windows == replay.matched_windows).all()
    assert (replay.default_agreement == 1).all()
    assert (replay.native_macro_f1 == replay.default_macro_f1).all()
    for model in evaluation()["models"]:
        if not model["packaged"]:
            continue
        rows = replay.loc[replay.model_id == model["id"]].set_index("animal_id")
        assert set(rows.index) == {"pooled", *(a["id"] for a in model["animals"])}
        pooled = rows.loc["pooled"]
        assert pooled.native_windows == sum(a["windows"] for a in model["animals"])
        assert pooled.native_accuracy == pytest.approx(model["accuracy"])
        assert pooled.native_macro_f1 == pytest.approx(model["macro_f1"])
