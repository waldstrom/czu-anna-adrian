"""The research snapshot must work outside a Git checkout and without the old UI."""
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from reproduction import verify

RUNNER = Path(__file__).resolve().parents[1] / "reproduction"


def test_archive_matches_paper_from_another_directory(tmp_path):
    result = subprocess.run([sys.executable, str(RUNNER / "verify.py")], cwd=tmp_path,
                            check=True, capture_output=True, text=True)
    assert "23 recorded source hashes" in result.stdout
    assert "15 recordings, the event workbook and 4 fitted models" in result.stdout


def test_archive_rejects_changed_scientific_code():
    provenance = verify.read(verify.MODELS / "provenance.json")
    provenance["scientific_identity"]["source"]["engine.py"] = "0" * 64
    with pytest.raises(ValueError, match="engine.py"):
        verify.check_archive(provenance, verify.read(verify.MODELS / "evaluation.json"))


@pytest.mark.skipif(sys.platform != "linux", reason="The scheduler uses Linux process and file locks")
def test_scheduler_from_a_zip_without_executable_bits(tmp_path):
    # Copy just the runner. No Git history, old application or Studio on the import path.
    runner = tmp_path / "archive with spaces" / "reproduction"
    shutil.copytree(RUNNER / "validation_studio", runner / "validation_studio",
                    ignore=shutil.ignore_patterns("__pycache__"))
    launcher = runner / "apollo.sh"
    shutil.copyfile(RUNNER / "apollo.sh", launcher)
    env = {**os.environ, "APOLLO_PYTHON": sys.executable, "PYTHONPATH": ""}
    result = subprocess.run(["bash", str(launcher), "start", "--help"], cwd=tmp_path,
                            env=env, capture_output=True, check=True, text=True)
    assert "--inner-splits" in result.stdout and "--trials" in result.stdout


@pytest.mark.skipif(sys.platform != "linux", reason="The scheduler uses Linux process and file locks")
def test_original_planner_expands_all_candidates(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(RUNNER))
    from validation_studio import apollo_tasks, revision_data as data

    # The planner accepts a revised CSV. Give every animal all seven behaviours.
    source = tmp_path / "test.csv"
    with source.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=data.OUTPUT_COLUMNS)
        writer.writeheader()
        for animal in range(1, 8):
            for i in range(320):
                code = i // 40
                label = data.BEHAVIORS[code]
                event = 0 if label == "Other" else code + 1
                writer.writerow(dict(Animal_ID=f"DT{animal}", Source_Animal_ID=f"123_DT{animal}",
                    Recording_ID=f"123_DT{animal}", Source_file=f"123_DT{animal}.txt", Source_line=i+2,
                    Timestamp=f"2024-01-0{animal}T00:00:{i//10:02d}.{i%10}00",
                    Category=label if event else "0", Marked_event_code=event, Original_event_code=event,
                    **{axis: (i + j) % 20 / 20 for j, axis in enumerate(data.RAW_AXES)}))

    apollo_tasks.prepare_plan(tmp_path / "run", source, "full", xgboost_device="cpu")
    plan = json.loads((tmp_path / "run/plan.json").read_text(encoding="utf-8"))
    assert len(plan["arms"]) == 20 and len(plan["animal_ids"]) == 7
    assert sum(job["kind"] == "fold" for job in plan["jobs"]) == 140
    assert plan["method"]["trials_per_study"] == 12 and plan["method"]["inner_splits"] == 3
