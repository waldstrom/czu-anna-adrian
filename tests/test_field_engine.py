"""Regression tests for desktop training, prediction and resource handling."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from validation_studio import engine, field_engine as field
from validation_studio.features import extract_features
from validation_studio.study_models import load_model


@pytest.fixture
def recordings():
    rng = np.random.default_rng(42)
    rows = []
    for animal in ("01", "02", "03"):
        frame = pd.DataFrame(dict(animal_id=animal, session="collar",
                             timestamp=pd.date_range("2026-01-01", periods=280, freq="100ms"),
                             label=np.repeat(["Active", "Still"], 140)))
        for col in ("acc_x", "acc_y", "acc_z", "mag_x", "mag_y", "mag_z"):
            frame[col] = rng.normal(size=len(frame)) + frame.label.eq("Active")
        rows.append(frame)
    return pd.concat(rows, ignore_index=True)


def run(frame, folder, mode="training", **kwargs):
    kwargs.setdefault("device", "cpu")
    result = field.run_field(frame, folder, mode=mode, rounds=3, **kwargs)
    json.dumps(result, allow_nan=False)
    assert all((folder / name).is_file() for name in result["files"])
    return result


def test_fit_heldout_scores_exports_and_resume(tmp_path, recordings):
    folder = tmp_path / "fit"
    result = run(recordings, folder)
    assert result["windows"] == 84
    assert [f["animal_id"] for f in result["metrics"]["folds"]] == ["01", "02", "03"]
    output = pd.read_csv(folder / "predictions.csv")
    assert np.allclose(output.probability_0 + output.probability_1, 1)
    assert result["metrics"]["oa"] == (output.prediction == output.observed).mean()
    assert "vedba__mean" in pd.read_csv(folder / "features.csv.gz")
    assert 0 < len(result["charts"]["importance"]) <= 15
    for i, curve in enumerate(result["charts"]["classes"]):
        assert curve["ap"] == result["metrics"]["per_class"][i]["average_precision"]
        assert 1 < len(curve["pr"]) <= 150
        assert curve["pr"][0][0] == 0 and curve["pr"][-1][0] == 1
    tuned = run(recordings, tmp_path / "continued", "finetune", model_dir=folder)
    assert tuned["metrics"] is None and "predictions.csv" not in tuned["files"]
    assert field._load(tmp_path / "continued")["booster"].num_boosted_rounds() == 6
    assert field._load(folder)["booster"].num_boosted_rounds() == 3
    inference = run(recordings.drop(columns="label"), tmp_path / "predict", "inference",
                    model_dir=tmp_path / "continued", threshold=1)
    assert inference["counts"] == {"Uncertain": 84}
    assert inference["bout_count"] == 3
    assert [row["seconds"] for row in inference["bouts"]] == [28, 28, 28]


def test_training_isolated_by_animal_and_class_alignment(tmp_path, recordings):
    # Only one animal exhibits a third behaviour. Its own held-out class
    # probability must stay zero, including when that animal is perturbed.
    recordings.loc[:39, "label"] = "Rare"
    result = run(recordings, tmp_path / "first")
    assert result["metrics"]["folds"][0]["missing_train_classes"] == ["Rare"]
    assert result["classes"] == ["Active", "Rare", "Still"]
    first = pd.read_csv(tmp_path / "first/predictions.csv")
    assert (first.loc[:27, "probability_1"] == 0).all()
    recordings.loc[:279, "acc_z"] += 1000
    run(recordings, tmp_path / "second")
    x1 = pd.read_csv(tmp_path / "first/features.csv.gz")
    x2 = pd.read_csv(tmp_path / "second/features.csv.gz")
    pd.testing.assert_frame_equal(x1.iloc[28:], x2.iloc[28:])


@pytest.mark.parametrize("native", [True, False])
def test_inference_identical_to_studio_and_ignores_labels(tmp_path, recordings, native):
    sample = recordings.iloc[:280].copy()
    if native:
        # A logger alternating 90 and 102 ms has a mean rate of 10.42 Hz.
        steps = np.tile([90, 102], 140)
        steps[0] = 0
        sample["timestamp"] = pd.Timestamp("2026-01-01") + pd.to_timedelta(steps.cumsum(), unit="ms")
    sample["label"] = np.where(np.arange(len(sample)) % 2, "", "Other")
    sample["vedba"] = -9999.
    result = run(sample, tmp_path / "study", "inference", model_dir="motion-6")
    assert result["windows"] == (26 if native else 28)
    bundle = load_model("motion-6")
    cfg = bundle["config"]
    cfg["columns"] = {k: k if k in sample and k != "label" else None for k in cfg["columns"]}
    sample.to_csv(tmp_path / "sample.csv", index=False)
    rows, audit = engine._prepare(tmp_path / "sample.csv", cfg, for_inference=True)
    assert audit["ok"], audit["errors"]
    prepared = field._rows(sample, cfg, inference=True)
    np.testing.assert_array_equal(prepared["_sample_end_ns"], rows["_sample_end_ns"])
    assert prepared["_segment"].nunique() == 1
    batch = extract_features(rows, cfg)
    _, expected = engine._predict(bundle, batch.X, bundle["classes"])
    output = pd.read_csv(tmp_path / "study/predictions.csv")
    assert set(output.samples) == ({10, 11} if native else {10})
    np.testing.assert_allclose(output.filter(regex="^probability_"), expected, atol=1e-7)
    assert "observed" not in output


@pytest.mark.parametrize("model_id", ["motion-6", "posture-no-mag-6"])
def test_continue_study_model_freezes_schema_and_pools_running_and_trotting(tmp_path, recordings, model_id):
    study = load_model(model_id)
    recordings["label"] = np.repeat(["Running", "Trotting", "Foraging", "Resting",
                                     "Sleeping", "Vigilance", "Walking"], 120)
    result = run(recordings, tmp_path / "fit", "finetune", model_dir=model_id, loao=False)
    assert result["counts"]["Fast locomotion"] == 24
    assert result["classes"] == study["classes"]
    model = field._load(tmp_path / "fit")
    assert model["features"] == study["feature_names"]
    np.testing.assert_array_equal(model["medians"], study["imputer"].statistics_)
    assert model["booster"].num_boosted_rounds() == study["model"].get_booster().num_boosted_rounds() + 3
    assert model["config"]["label_pooling"] == "locomotion"
    run(recordings.iloc[:280], tmp_path / "predict", "inference", model_dir=tmp_path / "fit")
    with pytest.raises(ValueError, match="every original class"):
        run(recordings.iloc[:360], tmp_path / "bad", "finetune", model_dir=model_id)


def test_gaps_and_missing_labels_are_not_targets_or_bridged(tmp_path, recordings):
    frame = recordings.iloc[:280].copy()
    frame.loc[:9, "label"] = ""
    frame.loc[10:19, "label"] = "Other"
    frame.loc[20, "label"] = "Transition"
    frame.loc[60:, "timestamp"] += np.timedelta64(2, "s")
    result = run(frame, tmp_path / "fit", loao=False)
    assert result["windows"] == 25
    assert result["metrics"] is None
    inferred = run(frame, tmp_path / "infer", "inference", model_dir=tmp_path / "fit", threshold=1)
    assert [b["seconds"] for b in inferred["bouts"]] == [6, 22]
    assert inferred["bouts"][0]["end"] == "2026-01-01T00:00:06.000"
    assert inferred["bouts"][1]["start"] == "2026-01-01T00:00:08.000"


def test_bout_preview_preserves_first_selected_recording(tmp_path, recordings):
    frame = pd.concat([recordings.iloc[560:], recordings.iloc[:560]], ignore_index=True)
    inferred = run(frame, tmp_path / "infer", "inference", model_dir="motion-6", threshold=1)
    assert [item["animal_id"] for item in inferred["bouts"]] == ["03", "01", "02"]


def test_guardrails(tmp_path, recordings, monkeypatch):
    with pytest.raises(ValueError, match="magnetometry"):
        run(recordings.drop(columns="mag_y"), tmp_path, "inference", model_dir="motion-6")
    with pytest.raises(ValueError, match="LOAO needs"):
        run(recordings.iloc[:280], tmp_path)
    with pytest.raises(ValueError, match="Overlapping"):
        run(pd.concat([recordings, recordings]), tmp_path)
    with pytest.raises(ValueError, match="2–32"):
        run(recordings.iloc[:140], tmp_path)
    with pytest.raises(ValueError, match="one training class"):
        run(recordings[recordings.label.eq("Still") | recordings.animal_id.eq("01")], tmp_path)
    with pytest.raises(ValueError, match="label"):
        run(recordings.assign(label=""), tmp_path)
    with pytest.raises(ValueError, match="confidence"):
        run(recordings, tmp_path, threshold=1.1)
    monkeypatch.setattr(field, "_memory", lambda: (10**9, 100))
    with pytest.raises(ValueError, match="Estimated RAM"):
        run(recordings, tmp_path)


def test_corrupt_local_model_rejected(tmp_path, recordings):
    run(recordings, tmp_path / "fit", loao=False)
    (tmp_path / "fit/model.ubj").write_bytes(b"damaged model")
    with pytest.raises(ValueError, match="changed"):
        run(recordings, tmp_path / "infer", "inference", model_dir=tmp_path / "fit")


def test_model_from_newer_xgboost_rejected_before_older_runtime_can_misread_intercepts(tmp_path, recordings):
    run(recordings, tmp_path / "fit", loao=False)
    manifest = tmp_path / "fit/model.json"
    metadata = json.loads(manifest.read_text())
    metadata["xgboost_version"] = "100.0.0"
    manifest.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="newer XGBoost"):
        field._load(tmp_path / "fit")


def test_detected_gpu_probe_failure_and_runtime_retry(tmp_path, recordings, monkeypatch):
    monkeypatch.setattr(field.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout="GPU, driver, free"))
    def probe(device):
        if device == "cuda":
            raise RuntimeError("no CUDA kernel")
        return 9.0

    monkeypatch.setattr(field, "_probe", probe)
    assert field.hardware()["cuda_ready"] is None
    report = field.hardware(probe=True)
    assert not report["cuda_ready"] and report["benchmark_ms"]["cpu"] == 9
    assert "no CUDA kernel" in report["detail"]
    result = run(recordings, tmp_path / "bad-probe", device="auto")
    assert result["device"] == "cpu" and "no CUDA kernel" in result["warnings"][0]
    monkeypatch.setattr(field, "_probe", lambda device: 1.)
    original = field._compute
    attempts = []

    def compute(batch, mode, base, classes, loao, params, log):
        attempts.append(params["device"])
        if params["device"] == "cuda":
            raise RuntimeError("out of GPU memory")
        return original(batch, mode, base, classes, loao, params, log)

    monkeypatch.setattr(field, "_compute", compute)
    retried = run(recordings, tmp_path / "retry", device="cuda")
    assert attempts == ["cuda", "cpu"]
    assert retried["device"] == "cpu" and "out of GPU memory" in retried["warnings"][0]
