import csv
import sys
from pathlib import Path

import pytest

if sys.platform != "linux":
    pytest.skip("The Apollo task runner uses Linux workspace locks", allow_module_level=True)

from validation_studio import apollo_tasks as tasks
from validation_studio import revision_data
from validation_studio.runtime import read_json, write_json


@pytest.fixture
def recordings(tmp_path):
    path = tmp_path / "Revised_continuous_logger_data.csv"
    labels = list(revision_data.BEHAVIORS)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=revision_data.OUTPUT_COLUMNS)
        writer.writeheader()
        for k in range(1, 8):
            animal = f"DT{k}"
            for i in range(320):
                label = labels[(i // 40) % len(labels)]
                row = dict(Animal_ID=animal, Source_Animal_ID="123_" + animal,
                           Recording_ID="123_" + animal, Timestamp=f"2024-01-{k:02d}T00:00:{i // 10:02d}.{(i % 10) * 100:03d}",
                           Category="0" if label == "Other" else label, Marked_event_code=0 if label == "Other" else labels.index(label) + 1,
                           Original_event_code=labels.index(label) + 1, Source_file=animal + ".txt", Source_line=i + 2)
                row.update({axis: (i + k + pos) % 29 / 20 for pos, axis in enumerate(revision_data.RAW_AXES)})
                writer.writerow(row)
    return path


def _plan(tmp_path, recordings, preset, ids, backend):
    run = tmp_path / ("run-" + preset)
    manifest = tasks.prepare_plan(run, recordings, preset, experiment_ids=ids, threads=1,
                                  xgboost_device=backend, cache_dir=tmp_path / "cache")
    write_json(run / "manifest.json", manifest)
    return run, manifest, read_json(run / "plan.json")


def test_loao_graph_freezes_distinct_model_seeds_resources_and_paired_targets(tmp_path, recordings):
    run, manifest, plan = _plan(tmp_path, recordings, "loao", ["motion", "motion-6"], "cuda")
    groups = {arm["id"]: arm for arm in plan["arms"]}
    assert len(groups) == 4 and len(manifest["jobs"]) == 4 * 8 + 1
    assert groups["motion-6-random_forest"]["model_index"] == 1
    assert groups["motion-6-random_forest"]["config"]["models"] == ["random_forest"]
    assert groups["motion-6"]["config"]["label_pooling"] == "locomotion"
    assert all(not arm["config"]["deployment"]["fit_final"] for arm in groups.values())
    assert all(arm["expected_evaluation"] == "fixed_loao" for arm in groups.values())
    for arm in groups.values():
        jobs = [j for j in plan["jobs"] if j.get("arm") == arm["id"]]
        assert [j["fold"] for j in jobs[:-1]] == list(range(1, 8))
        assert jobs[-1]["depends_on"] == [j["id"] for j in jobs[:-1]]
        assert jobs[-1]["resource"] == "cpu"
        assert {j["resource"] for j in jobs[:-1]} == ({"gpu"} if arm["model"] == "xgboost" else {"cpu"})
    rf = next(s for s in plan["paper_specs"] if s["stage_id"] == "motion-6-random_forest")
    assert (rf["baseline_id"], rf["pooling_source_stage"]) == ("motion-6", "motion-random_forest")
    assert tasks.validate_resume(run)["source"]["sha256"] == manifest["source_sha256"]


def test_presets_keep_original_csv_and_guard_dataset_and_plan(tmp_path, recordings):
    run, manifest, plan = _plan(tmp_path, recordings, "full", ["local"], "cuda")
    assert plan["arms"][0]["config"]["deployment"]["fit_final"] and plan["jobs"][-2]["resource"] == "gpu"
    assert list(plan["screening"]["animal_ids"]) and len(plan["animal_ids"]) == 7
    cached = Path(manifest["dataset_path"])
    initial = cached.read_bytes()
    recordings.write_bytes(b"rewritten external input")
    assert cached.read_bytes() == initial
    cached.write_bytes(b"corrupt local source")
    with pytest.raises(ValueError, match="registered dataset"):
        tasks.validate_resume(run)
    plan["threads"] += 1
    write_json(run / "plan.json", plan)
    with pytest.raises(ValueError, match="frozen run manifest"):
        tasks.validate_resume(run)


@pytest.mark.parametrize("preset", ["quick", "loao"])
def test_real_fixed_cpu_fit_and_combined_report(tmp_path, recordings, preset):
    run, manifest, plan = _plan(tmp_path, recordings, preset, ["local"], "cpu")
    for job in manifest["jobs"]:
        paths = tasks.run_job(run, job, device="cpu", threads=1)
        assert paths and all(path.is_file() for path in paths)
    phase = "screening" if preset == "quick" else "cv"
    folder = run / "outputs" / phase / "local"
    analysis = read_json(folder / "analysis_result.json")
    assert analysis["summary"]["input_sha256"] == manifest["source_sha256"]
    heldouts = [fold["test_animals"][0] for fold in analysis["folds"]]
    assert heldouts == (plan["screening"]["animal_ids"] if preset == "quick" else plan["animal_ids"])
    assert analysis["evaluation_kind"] == ("screening" if preset == "quick" else "fixed_loao")
    assert (run / "outputs/workbench/overall.csv").is_file()
    if preset == "loao":
        paper = read_json(run / "outputs/paper/comparisons.json")
        assert paper["completed"] == 1 and paper["rows"][0]["n_animals"] == 7
        assert "fixed-parameter" in (folder / "index.html").read_text()
