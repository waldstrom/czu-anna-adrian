"""Cross-check the published recording timelines without the Apollo workspace."""
import json

import numpy as np
import pandas as pd
import pytest

from scripts.build_paper_series import score_part
from validation_studio.study_models import ROOT, evaluation


def test_every_held_out_window_contributes_once_to_each_model():
    series = json.loads((ROOT / "paper_series.json").read_text(encoding="utf-8"))
    study = evaluation()
    assert series["run_id"] == study["run_id"]
    labels = {m["id"]: [c["label"] for c in m["classes"]] for m in study["models"]}
    assert series["classes"] == labels
    sessions = series["sessions"]
    assert len(sessions) == len({s["id"] for s in sessions}) == study["sessions"] == 15
    assert sum(s["rows"] for s in sessions) == study["rows"]
    assert sum(s["windows"] for s in sessions) == study["windows"]
    assert {(s["fold"], s["animal"]) for s in sessions} == {(i, f"DT{i}") for i in range(1, 8)}
    summary = pd.read_csv(ROOT / "paper_series.csv", dtype={"logger": str}).set_index(["id", "model_id"])
    assert summary.index.is_unique and len(summary) == 300
    matrices = {k: np.zeros((len(v), len(v)), dtype=int) for k, v in labels.items()}
    for session in sessions:
        assert set(session["models"]) == set(labels)
        assert session["id"].startswith(session["logger"] + "_" + session["animal"])
        span = (pd.Timestamp(session["end"]) - pd.Timestamp(session["start"])).total_seconds()
        assert session["seconds"] == span
        assert session["rate_hz"] == round((session["rows"] - 1) / span, 6)
        for key, model in session["models"].items():
            row = summary.loc[(session["id"], key)]
            assert row.logger == session["logger"]
            assert row.windows == session["windows"]
            start, length, truth, call = np.asarray(model["timeline"]).T
            assert start[0] >= 0 and (length > 0).all()
            assert (start[1:] >= (start + length)[:-1]).all()
            assert start[-1] + length[-1] <= span + .15
            assert length.sum() == session["windows"]
            matrix = np.zeros_like(matrices[key])
            np.add.at(matrix, (truth, call), length)
            matrices[key] += matrix
            support = matrix.sum(axis=1)
            observed = support > 0
            f1 = 2 * matrix.diagonal()[observed] / (support + matrix.sum(axis=0))[observed]
            assert model["macro_f1"] == pytest.approx(f1.mean())
            assert model["accuracy"] == pytest.approx(matrix.trace() / matrix.sum())
            assert row.macro_f1 == pytest.approx(model["macro_f1"])
            assert row.accuracy == pytest.approx(model["accuracy"])
            for i, label in enumerate(labels[key]):
                assert model["observed"][label] == support[i] == row["observed_" + label]
                assert model["predicted"][label] == matrix[:, i].sum() == row["predicted_" + label]
    for model in study["models"]:
        assert matrices[model["id"]].tolist() == model["confusion"]


def test_original_example_matches_second_for_second():
    series = json.loads((ROOT / "paper_series.json").read_text(encoding="utf-8"))
    example = next(s for s in series["sessions"] if s["id"] == "032_DT1_3")
    labels = series["classes"]["motion-6"]
    expanded = [(t, labels[ref], labels[pred])
                for offset, length, ref, pred in example["models"]["motion-6"]["timeline"]
                for t in range(offset, offset + length)]
    data = pd.read_csv(ROOT / "paper_example.csv")
    assert expanded == list(data[["elapsed_seconds", "label", "prediction"]].itertuples(index=False, name=None))


def test_bouts_ignore_other_track_changes_but_split_at_gaps():
    session = {"id": "A", "start": "1970-01-01", "seconds": 6}
    starts = np.array([0, 1, 2, 3, 5]) * 10**9
    frame = pd.DataFrame({"window_start_ns": starts, "window_end_ns": starts + 10**9,
                          "label": list("AABBB"), "prediction": list("ABBBB")})
    scores = score_part(frame, ["A", "B"], session)
    assert scores["timeline"] == [[0, 1, 0, 0], [1, 1, 0, 1], [2, 2, 1, 1], [5, 1, 1, 1]]
    assert scores["observed_bouts"] == scores["predicted_bouts"] == {"A": 1, "B": 2}
    empty = score_part(frame.iloc[:0], ["A", "B"], session)
    assert empty["timeline"] == []
    assert empty["accuracy"] is empty["macro_f1"] is None
