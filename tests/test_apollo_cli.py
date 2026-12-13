"""Exercise the SSH submission contract and crash-safe publication."""
import os
import sys

import pytest

if sys.platform != "linux":
    pytest.skip("The headless Apollo launcher targets Linux", allow_module_level=True)

from validation_studio import apollo, apollo_scheduler, apollo_tasks
from validation_studio.runtime import read_json, write_json


def test_submission_budgets_are_explicit_and_local_calibration_keeps_four_slots(tmp_path):
    inventory = {"cpu": {"logical": 192, "affinity": list(range(192))},
                 "gpus": [{"index": i, "uuid": f"GPU-{i}"} for i in range(4)]}
    args = apollo._parser().parse_args(["start", "--cpu-budget", "192"])
    write_json(tmp_path / "benchmark-defaults.json", {"cpu_budget": 192, "gpu_indices": [0, 1, 2, 3],
               "machine": apollo._machine_key(inventory), "recommended_threads_per_job": 96})
    resources = apollo._resources(args, inventory, tmp_path)
    assert resources["threads_per_job"] == 48 and resources["gpus"] == [0, 1, 2, 3]
    assert "benchmark" in resources["thread_policy"]
    args.cpu_budget = 2
    with pytest.raises(ValueError, match="per selected GPU"):
        apollo._resources(args, inventory, tmp_path)
    args.cpu_budget = 192
    cpu_host = {**inventory, "gpus": []}
    with pytest.raises(ValueError, match="cpu-only"):
        apollo._resources(args, cpu_host, tmp_path)
    args.cpu_only = True
    assert apollo._resources(args, cpu_host, tmp_path)["gpus"] == []
    args.cpu_budget = 256
    with pytest.raises(ValueError, match="exceeds"):
        apollo._resources(args, cpu_host, tmp_path)


def test_prepare_recovers_unpublished_plan_and_hands_over_resource_lease(tmp_path, monkeypatch):
    directory = tmp_path / "runs" / "science"
    directory.mkdir(parents=True)
    write_json(directory / "submission.json", {
        "source": str(tmp_path), "preset": "quick", "experiments": ["local"], "trials": 12, "inner_splits": 3,
        "resources": {"cpu_budget": 4, "threads_per_job": 1, "gpus": []}, "hardware": {}})
    old = directory / "plan.json"
    old.write_text("unpublished intermediate")
    def plan(staging, source, preset, **options):
        assert options["preparation_threads"] == 4 and options["threads"] == 1
        write_json(staging / "plan.json", {"jobs": ["sample"]})
        return {"jobs": ["sample"]}
    def start(path, *, resource_fd):
        assert read_json(path / "manifest.json")["gpu_probes"] == []
        with pytest.raises(ValueError, match="owns"):
            apollo._workspace_lease(directory.parent)
        assert os.fstat(resource_fd).st_ino == (directory.parent / ".apollo-resource.lock").stat().st_ino
    monkeypatch.setattr(apollo_tasks, "prepare_plan", plan)
    monkeypatch.setattr(apollo_scheduler, "launch", start)
    with apollo._workspace_lease(directory.parent) as lease:
        assert apollo._prepare(directory, os.dup(lease.fileno())) == 0
    assert read_json(directory / "preparation.json")["status"] == "submitted"
    assert next(directory.glob("unpublished-plan-*")).read_text() == "unpublished intermediate"


def test_preparation_detects_reused_pid(tmp_path):
    write_json(tmp_path / "preparation.json", {"status": "preparing", "pid": os.getpid(), "process_start": "wrong"})
    assert apollo._preparation_state(tmp_path)["status"] == "interrupted"
