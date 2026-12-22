"""Check the public study tables and prove common inconsistencies are detected."""
from collections import Counter
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from scripts import verify_results as checks


@pytest.fixture
def tables(tmp_path):
    for name in ("evaluation.json", "paper_series.json", "paper_series.csv",
                 "overall.csv", "animals.csv", "classes.csv"):
        shutil.copyfile(checks.MODELS / name, tmp_path / name)
    return tmp_path


def test_no_installed_packages_or_raw_inputs_needed(tables):
    script = Path(checks.__file__).resolve()
    process = subprocess.run([sys.executable, "-I", "-S", str(script), "--models", str(tables)],
                             cwd=tables, text=True, capture_output=True)
    assert process.returncode == 0, process.stderr
    assert "300 timelines" in process.stdout and "103,135 scored seconds" in process.stdout
    assert "76.27%" in process.stdout and "74.63%" in process.stdout


def test_macro_f1_averages_only_observed_classes():
    counts = Counter({("A", "A"): 6, ("A", "C"): 2, ("B", "A"): 1})
    metrics, classes = checks.scores(counts, ["A", "B", "C"])
    assert set(classes) == {"A", "B"}
    assert metrics == pytest.approx({"accuracy": 6 / 9, "macro_f1": (12 / 15 + 0) / 2})


@pytest.mark.parametrize("problem,expected", [
    ("fold", "animal or fold"),
    ("duplicate", "distinct recordings"),
    ("missing", "model coverage"),
    ("overlap", "overlapping"),
    ("class", "invalid class"),
    ("shift", "observed seconds"),
])
def test_changed_timelines_fail(tables, problem, expected):
    path = tables / "paper_series.json"
    series = json.loads(path.read_text(encoding="utf-8"))
    session = series["sessions"][0]
    timeline = session["models"]["motion-6"]["timeline"]
    if problem == "fold":
        session["fold"] = 2
    elif problem == "duplicate":
        series["sessions"][1] = session
    elif problem == "missing":
        session["models"].pop("motion")
    elif problem == "overlap":
        timeline[1][0] = timeline[0][0]
    elif problem == "class":
        timeline[0][2] = -1
    elif problem == "shift":
        # Preserve all counts and bouts but move the first contiguous block.
        end = timeline[0][0]
        for segment in timeline:
            if segment[0] != end:
                break
            end += segment[1]
            segment[0] -= 1
    path.write_text(json.dumps(series), encoding="utf-8")
    with pytest.raises(ValueError, match=expected):
        checks.verify(tables)


def test_confusion_mismatch_returns_error(tables, capsys):
    path = tables / "evaluation.json"
    study = json.loads(path.read_text(encoding="utf-8"))
    study["models"][0]["confusion"][0][0] += 1
    path.write_text(json.dumps(study), encoding="utf-8")
    assert checks.main(["--models", str(tables)]) == 1
    assert "motion-6 pooled confusion matrix" in capsys.readouterr().err


@pytest.mark.parametrize("filename,field", [
    ("overall.csv", "macro_f1"), ("animals.csv", "accuracy"),
    ("classes.csv", "support"), ("paper_series.csv", "predicted_bouts_Resting"),
])
def test_edited_table_fails(tables, filename, field):
    path = tables / filename
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    rows[0][field] = "123456"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match=field):
        checks.verify(tables)
