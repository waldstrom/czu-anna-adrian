"""Small held-out scores with ties and a different absent class on each deer."""
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from scripts import roc_auc


RAW = b"""session_id,animal_id,fold,window_start_ns,label,model,probability_0,probability_1,probability_2
s1,DT1,1,100,A,xgboost,0.8,0.1,0.1
s1,DT1,1,200,A,xgboost,0.8,0.1,0.1
s1,DT1,1,300,B,xgboost,0.8,0.1,0.1
s2,DT2,2,100,C,xgboost,0.1,0.1,0.8
s2,DT2,2,200,A,xgboost,0.7,0.1,0.2
s2,DT2,2,300,C,xgboost,0.2,0.1,0.7
"""
# Deliberately reverse JSON key order. Column names, not insertion order, identify the classes.
MAP = b'{"probability_2":"C","probability_1":"B","probability_0":"A"}'
SESSIONS = {("s1", "DT1", 1): 3, ("s2", "DT2", 2): 3}
MODEL = dict(id="motion", algorithm="xgboost", predictions_sha256=sha256(RAW).hexdigest(),
             classes=[dict(label="A", support=3, ap=25/36), dict(label="B", support=1, ap=1/6),
                      dict(label="C", support=2, ap=1)])


def make_study(tmp_path):
    models = [dict(MODEL, id=f"candidate-{i}") for i in range(20)]
    sessions = [dict(id=s, animal=a, fold=f, windows=n) for (s, a, f), n in SESSIONS.items()]
    (tmp_path / "evaluation.json").write_text(json.dumps(dict(run_id="test", windows=6, models=models)))
    (tmp_path / "paper_series.json").write_text(json.dumps(dict(run_id="test", sessions=sessions)))
    reference = tmp_path / "roc_auc"
    reference.mkdir()
    keys = [m["id"] for m in models]
    for key in keys:
        folder = tmp_path / "cv" / key
        folder.mkdir(parents=True)
        (folder / "predictions_oof.csv").write_bytes(RAW)
        (folder / "probability_columns.json").write_bytes(MAP)
    # Seven out of nine A-vs-rest pairs after half credit for ties. B ties every score.
    (reference / "overall.csv").write_text("model_id,pooled_macro_auc,mean_deer_macro_auc\n" +
        "".join(f"{key},{41/54},0.75\n" for key in keys))
    (reference / "classes.csv").write_text("model_id,label,auc_ovr\n" +
        "".join(f"{key},A,{7/9}\n{key},B,0.5\n{key},C,1\n" for key in keys))
    (reference / "animals.csv").write_text("model_id,animal_id,windows,eligible_classes,macro_auc\n" +
        "".join(f"{key},DT1,3,2,0.5\n{key},DT2,3,2,1\n" for key in keys))
    return tmp_path


class TestRocAuc(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.study = make_study(Path(tmp.name))

    def test_import_and_recompute_from_lossless_package(self):
        study = self.study
        with redirect_stdout(StringIO()):
            roc_auc.main(["--models", str(study), "--import-cv", str(study / "cv"), "--out", str(study / "out")])
        path = study / "oof/candidate-0/predictions_oof.parquet"
        self.assertEqual(roc_auc.original_csv(path), RAW)
        with self.assertRaisesRegex(ValueError, "Refusing to replace"):
            roc_auc.verify(study, study / "cv")
        (study / "cv").rename(study / "offline")
        for name, computed in roc_auc.verify(study).items():
            pd.testing.assert_frame_equal(pd.read_csv(study / "out" / f"{name}.csv"), computed)
        roc_auc.pack_csv(RAW.replace(b"s1,DT1,1,100", b"s1,DT1,1,101"), path)
        with self.assertRaisesRegex(ValueError, "candidate-0.*SHA-256"):
            roc_auc.verify(study)

    def test_no_partial_import_if_reference_disagrees(self):
        study = self.study
        for table in ("classes", "animals", "overall"):
            with self.subTest(table=table):
                path = study / "roc_auc" / f"{table}.csv"
                original = path.read_bytes()
                frame = pd.read_csv(path)
                frame.iloc[-1, -1] = 0
                frame.to_csv(path, index=False)
                with self.assertRaisesRegex(ValueError, table + ".csv"):
                    roc_auc.verify(study, study / "cv")
                self.assertFalse((study / "oof").exists())
                path.write_bytes(original)

    def test_invalid_rows_rejected_even_with_matching_digest(self):
        for source, replacement, message in [
            (b"s2,DT2,2", b"s2,DT2,1", "fold coverage"),
            (b"s1,DT1,1,200", b"s1,DT1,1,100", "duplicate windows"),
            (b"0.8,0.1,0.1", b"0.9,0.1,0.1", "invalid probabilities"),
            (b"0.8,0.1,0.1", b"NaN,0.1,0.1", "invalid probabilities"),
            (b"0.8,0.1,0.1", b"0.1,0.1,0.8", "average precision"),
        ]:
            raw = RAW.replace(source, replacement)
            model = dict(MODEL, predictions_sha256=sha256(raw).hexdigest())
            with self.subTest(replacement=replacement), self.assertRaisesRegex(ValueError, message):
                roc_auc.candidate(raw, MAP, model, SESSIONS)

    def test_wrong_class_column_mapping(self):
        with self.assertRaisesRegex(ValueError, "column map"):
            roc_auc.candidate(RAW, MAP.replace(b'"A"', b'"B"'), MODEL, SESSIONS)


class TestStudyAuc(unittest.TestCase):
    def test_published_coverage_and_macro_means(self):
        root = roc_auc.MODELS
        study = json.loads((root / "evaluation.json").read_bytes())
        overall = pd.read_csv(root / "roc_auc/overall.csv").set_index("model_id", verify_integrity=True)
        classes = pd.read_csv(root / "roc_auc/classes.csv").set_index(["model_id", "label"], verify_integrity=True)
        animals = pd.read_csv(root / "roc_auc/animals.csv").set_index(["model_id", "animal_id"], verify_integrity=True)
        self.assertEqual((len(overall), len(classes), len(animals)), (20, 130, 140))
        self.assertTrue(classes.auc_ovr.between(0, 1).all() and animals.macro_auc.between(0, 1).all())
        for model in study["models"]:
            key = model["id"]
            pooled, deer = classes.loc[key], animals.loc[key]
            self.assertCountEqual(pooled.index, [row["label"] for row in model["classes"]])
            self.assertEqual(deer.windows.to_dict(), {row["id"]: row["windows"] for row in model["animals"]})
            self.assertTrue(deer.eligible_classes.between(2, len(pooled)).all())
            self.assertAlmostEqual(overall.loc[key, "pooled_macro_auc"], pooled.auc_ovr.mean(), places=10)
            self.assertAlmostEqual(overall.loc[key, "mean_deer_macro_auc"], deer.macro_auc.mean(), places=10)
        roc_auc.verify(root)
