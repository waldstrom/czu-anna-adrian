"""Rebuilt figures and feature shares must stay with the selected study."""
import shutil

import pandas as pd

from scripts import build_sensor_shap as shap, build_study_figures as figures


def test_shap_uses_rebuilt_tables_and_models(tmp_path, monkeypatch):
    for name in ("evaluation.json", "paper_series.json"):
        data = shap.read(shap.ROOT / name)
        data["run_id"] = "replication"
        shap.write_json(tmp_path / name, data)
    shutil.copy(shap.ROOT / "provenance.json", tmp_path)
    for key in shap.MODEL_IDS:
        shutil.copytree(shap.ROOT / key, tmp_path / key)
        path = tmp_path / key / "model.json"
        shap.write_json(path, dict(shap.read(path), purpose="replication"))

    # The numerical tests exercise feature extraction and TreeSHAP separately.
    def features(path, sample, session, schemas, cache, source_key):
        return {key: pd.DataFrame(index=sample["seconds"]) for key in schemas}

    monkeypatch.setattr(shap, "recording_features", features)
    monkeypatch.setattr(shap, "sensor_shares", lambda model, frame: {"purpose": model["purpose"]})
    shap.main(["--models", str(tmp_path)])
    report = shap.read(tmp_path / "sensor_shap.json")
    assert report["run_id"] == "replication"
    for key in shap.MODEL_IDS:
        assert report["models"][key]["purpose"] == "replication"
        assert report["models"][key]["metadata_sha256"] == shap.digest(tmp_path / key / "model.json")


def test_figures_use_rebuilt_study(tmp_path):
    for name in ("evaluation.json", "paper_example.csv"):
        shutil.copy(shap.ROOT / name, tmp_path)
    figures.main(["--models", str(tmp_path)])
    for name in ("overview.png", "paper_example.png"):
        assert (tmp_path / name).read_bytes().startswith(b"\x89PNG")
