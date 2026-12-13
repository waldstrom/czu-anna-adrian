"""Exercise the Linux scheduler with real detached workers and simulated GPU telemetry."""
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import pytest

if sys.platform != "linux":
    pytest.skip("Apollo deployment targets Linux", allow_module_level=True)

from validation_studio import apollo_scheduler as scheduler
from validation_studio.runtime import write_json


@pytest.fixture
def cluster(tmp_path):
    root = tmp_path / "src"
    package = root / "validation_studio"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    for name in ("apollo_scheduler.py", "runtime.py"):
        shutil.copyfile(Path(scheduler.__file__).with_name(name), package / name)
    (package / "apollo_hardware.py").write_text("""
def gpu_inventory():
    return [{"index": i, "uuid": "GPU-" + str(i), "free_mib": 30000, "total_mib": 32000} for i in range(4)]

def available_memory_bytes():
    return 12 * 1024**3

def hardware_snapshot(path):
    return {"cpu": {"logical": 12}, "memory": {"available_bytes": 12 * 1024**3}}
""")
    (package / "apollo_tasks.py").write_text("""
import json, os, time
def run_job(run_dir, job, *, threads, device, progress=None, cancelled=None):
    key = job['id']
    output = run_dir / ('evidence-' + key + '.json')
    with (run_dir / ('calls-' + key)).open('a') as stream:
        stream.write('called\\n')
    progress({'stage': 'fit', 'message': 'test fit ' + key})
    if (run_dir / ('fail-' + key)).exists():
        raise ValueError('injected fit failure')
    deadline = time.monotonic() + 30
    while job.get('hold') and not (run_dir / 'release').exists():
        if time.monotonic() > deadline or cancelled():
            raise RuntimeError('stopped test worker')
        time.sleep(.025)
    assert all((run_dir / ('evidence-' + dep + '.json')).exists() for dep in job['depends_on'])
    output.write_text(json.dumps({'pid': os.getpid(), 'device': device, 'mask': os.environ['CUDA_VISIBLE_DEVICES'],
                                  'threads': threads, 'omp': os.environ['OMP_NUM_THREADS'],
                                  'blas': os.environ['OPENBLAS_NUM_THREADS']}))
    return [output]
""")
    return root


def make_run(tmp_path, jobs, name="first", *, budget=10, ram=128):
    run = tmp_path / "runs" / name
    run.mkdir(parents=True)
    write_json(run / "manifest.json", {"resources": {"cpu_budget": budget, "threads_per_job": 2,
               "gpus": [0, 1, 2, 3], "min_free_vram_mib": 1024, "job_ram_mib": ram}, "jobs": jobs})
    return run


def job(key, resource, dependencies=(), hold=False):
    return {"id": key, "resource": resource, "kind": "fold", "depends_on": list(dependencies), "hold": hold}


def launch(cluster, run, function="launch"):
    # Launch from another short-lived "SSH shell". Its exit must not end the scheduler.
    program = ("from pathlib import Path; from validation_studio import apollo_scheduler as s; "
               f"r=Path({str(run)!r}); print(s.launch(r))" if function == "launch" else
               f"from pathlib import Path; from validation_studio import apollo_scheduler as s; print(s.control(Path({str(run)!r}),{function!r}))")
    return subprocess.run([sys.executable, "-c", program], cwd=cluster, capture_output=True, text=True, timeout=12)


def wait_for(condition, limit=12):
    until = time.monotonic() + limit
    while time.monotonic() < until:
        if value := condition():
            return value
        time.sleep(.05)
    pytest.fail("Timed out waiting for Apollo test condition")


def settled(run, phase):
    value = scheduler.status(run)
    return value if value["status"] == phase and not value["supervisor_alive"] else None


def test_four_gpu_slots_global_cpu_budget_pause_resume_and_artifact_checks(cluster, tmp_path):
    ids = [f"gpu{i}" for i in range(5)]
    jobs = [job(key, "gpu", hold=True) for key in ids] + [job("forest", "cpu", hold=True),
            job("reports", "cpu", [*ids, "forest"])]
    run = make_run(tmp_path, jobs)
    assert launch(cluster, run).returncode == 0
    try:
        def first_batch():
            active = scheduler.status(run).get("active", [])
            return active if len(active) == 5 else None
        batch = wait_for(first_batch)
        assert len({x["pid"] for x in batch}) == 5
        assert {x["gpu_index"] for x in batch} == {0, 1, 2, 3, None}
        assert sum(x["threads"] for x in batch) == 10
        other = make_run(tmp_path, [job("other", "cpu")], name="other")
        conflict = launch(cluster, other)
        assert conflict.returncode != 0 and "resource lease is active" in conflict.stderr
        scheduler.control(run, "pause")
        wait_for(lambda: scheduler.status(run)["status"] == "pausing")
        (run / "release").touch()
        assert wait_for(lambda: settled(run, "paused"))["counts"]["completed"] == 5
        assert not (run / "calls-gpu4").exists()
        assert launch(cluster, run, "resume").returncode == 0
        assert wait_for(lambda: settled(run, "completed"))["counts"]["completed"] == 7
        for item in jobs:
            evidence = json.loads((run / f"evidence-{item['id']}.json").read_text())
            assert (run / f"calls-{item['id']}").read_text().splitlines() == ["called"]
            assert evidence["omp"] == "2" and evidence["blas"] == "1"
            if item["resource"] == "gpu":
                assert evidence["device"] == "cuda:0" and evidence["mask"].startswith("GPU-")
            else:
                assert evidence["device"] == "cpu" and evidence["mask"] == ""
        (run / "evidence-forest.json").write_text("corruption")
        assert launch(cluster, run, "resume").returncode == 0
        error = wait_for(lambda: settled(run, "failed"))["error"]
        assert "checkpoint evidence" in error and "forest" in error
    finally:
        (run / "release").touch()
        if scheduler.status(run)["supervisor_alive"]:
            scheduler.control(run, "stop")


def test_crash_stop_retry_and_manifest_identity(cluster, tmp_path):
    run = make_run(tmp_path, [job("a", "cpu"), job("b", "cpu", ["a"], hold=True),
                             job("c", "cpu", ["b"])], budget=2)
    assert launch(cluster, run).returncode == 0
    try:
        wait_for(lambda: (run / "calls-b").exists())
        active = scheduler.status(run)
        pid = active["active"][0]["pid"]
        os.kill(active["supervisor_pid"], signal.SIGKILL)
        wait_for(lambda: not scheduler._proc_start(pid))
        assert scheduler.status(run)["status"] == "interrupted"
        assert launch(cluster, run, "resume").returncode == 0
        wait_for(lambda: (run / "calls-b").read_text().count("called") == 2)
        scheduler.control(run, "stop")
        assert wait_for(lambda: settled(run, "stopped"))["counts"]["completed"] == 1
        assert not (run / "calls-c").exists()
        (run / "release").touch()
        (run / "fail-c").touch()
        assert launch(cluster, run, "resume").returncode == 0
        failed = wait_for(lambda: settled(run, "failed"))
        assert "injected fit failure" in failed["failed_jobs"]["c"]
        (run / "fail-c").unlink()
        assert launch(cluster, run, "retry").returncode == 0
        assert wait_for(lambda: settled(run, "completed"))["completed_folds"] == 3
        assert (run / "calls-a").read_text().splitlines() == ["called"]
        manifest = json.loads((run / "manifest.json").read_text())
        manifest["resources"]["threads_per_job"] = 1
        write_json(run / "manifest.json", manifest)
        assert launch(cluster, run, "resume").returncode == 0
        assert "manifest changed" in wait_for(lambda: settled(run, "failed"))["error"]
    finally:
        (run / "release").touch()
        if scheduler.status(run)["supervisor_alive"]:
            scheduler.control(run, "stop")


def test_oversized_jobs_and_cyclic_dependencies_are_rejected(tmp_path):
    run = make_run(tmp_path, [job("deadlock", "cpu", ["deadlock"])])
    manifest = json.loads((run / "manifest.json").read_text())
    with pytest.raises(ValueError, match="cyclic"):
        scheduler._layout(manifest)
    manifest["resources"]["cpu_budget"] = 1
    with pytest.raises(ValueError, match="CPU budget"):
        scheduler._layout(manifest)


def test_handoff_of_held_lease_limits_concurrent_runs(cluster, tmp_path):
    run = make_run(tmp_path, [job("a", "gpu", hold=True)])
    other = make_run(tmp_path, [job("b", "cpu")], name="other")
    code = """
from pathlib import Path
from validation_studio.apollo_scheduler import launch, _lock
import sys
run = Path(sys.argv[1])
with _lock(run.parent / '.apollo-resource.lock') as lease:
    launch(run, resource_fd=lease.fileno())
"""
    p = subprocess.run([sys.executable, "-c", code, str(run)], cwd=cluster, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    try:
        wait_for(lambda: (run / "calls-a").exists())
        assert launch(cluster, other).returncode != 0
        (run / "release").touch()
        assert wait_for(lambda: settled(run, "completed"))["counts"]["completed"] == 1
    finally:
        (run / "release").touch()


def test_foreign_gpu_identity_fails_before_launch(cluster, tmp_path):
    run = make_run(tmp_path, [job("a", "gpu")])
    manifest = json.loads((run / "manifest.json").read_text())
    manifest["resources"]["gpu_uuids"] = {"0": "GPU-replaced"}
    write_json(run / "manifest.json", manifest)
    assert launch(cluster, run).returncode == 0
    assert "physical UUID" in wait_for(lambda: settled(run, "failed"))["error"]
    assert not (run / "calls-a").exists()


def test_eta_discloses_missing_samples():
    jobs = {i: dict(job(i, resource), threads=2, kind=kind) for i, resource, kind in
            (("done", "gpu", "fold"), ("remaining", "gpu", "fold"), ("report", "cpu", "report"))}
    actual = scheduler._eta(jobs, {"done": {"elapsed_seconds": 20.}}, {"remaining": 5.}, 4, 2)
    assert actual["eta_seconds"] == 15. and actual["eta_unmeasured_jobs"] == 1
    assert "excluded" in actual["eta_scope"]
