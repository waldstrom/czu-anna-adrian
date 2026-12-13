"""Detached Linux fold scheduler for the Apollo workbench."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import ExitStack, contextmanager
import ctypes
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import sys
import time
import traceback
from uuid import uuid4

from .runtime import digest, now, write_json


def _read(path, default=None):
    try:
        with path.open(encoding="utf-8") as stream:
            return json.load(stream)
    except FileNotFoundError:
        return default


def _metadata(run, identifier):
    return run / ".scheduler" / "jobs" / identifier


def _event(run, message, *, job=None, **fields):
    value = {"at": now(), "message": str(message)[:1600], **fields}
    if job is not None:
        value["job"] = job
    # One append syscall per record, including reports from parallel fits.
    data = (json.dumps(value, default=str, ensure_ascii=True) + "\n").encode()
    with (run / "events.jsonl").open("ab", buffering=0) as stream:
        stream.write(data)


@contextmanager
def _lock(path, *, wait=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError as exc:
            stream.seek(0)
            raise RuntimeError(f"Apollo resource lease is active: {stream.read().strip() or path}.") from exc
        # Closing the last descriptor releases the lease. Detached children can
        # inherit it without any interval between checking and claiming it.
        yield stream


def _leases(stack, run, resource_fd=None):
    local = stack.enter_context(_lock(run / ".scheduler" / "supervisor.lock"))
    path = run.parent / ".apollo-resource.lock"
    if resource_fd is None:
        resource = stack.enter_context(_lock(path))
    else:
        # The preparer performs an atomic handoff. dup shares its file
        # description and exclusive flock, including across child exec.
        if not os.path.samestat(os.fstat(resource_fd), path.stat()):
            raise ValueError("The supplied Apollo resource lease belongs to another workspace.")
        resource = stack.enter_context(os.fdopen(os.dup(resource_fd), "r+"))
        fcntl.flock(resource, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for lease in (local, resource):
        lease.seek(0)
        lease.truncate()
        lease.write(str(run))
        lease.flush()
    return [local.fileno(), resource.fileno()]


def _proc_start(pid):
    try:
        info = Path(f"/proc/{int(pid)}/stat").read_text().rsplit(")", 1)[1].split()
        return None if info[0] == "Z" else info[19]  # kernel boot ticks
    except (FileNotFoundError, PermissionError, ValueError, IndexError, TypeError):
        return None


def _integer(value, name, minimum):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _layout(manifest):
    resource = manifest["resources"]
    cpu = _integer(resource["cpu_budget"], "cpu_budget", 1)
    default_threads = _integer(resource["threads_per_job"], "threads_per_job", 1)
    gpu_ids = resource.get("gpus", [])
    if len(set(gpu_ids)) != len(gpu_ids) or any(type(i) is not int or i < 0 for i in gpu_ids):
        raise ValueError("gpus must be distinct physical GPU indices.")
    jobs = {}
    for source in manifest["jobs"]:
        item = dict(source)
        key = item["id"]
        if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,159}", key) or key in jobs:
            raise ValueError(f"Invalid or duplicate Apollo job id: {key!r}")
        if item["resource"] not in {"cpu", "gpu"} or (item["resource"] == "gpu" and not gpu_ids):
            raise ValueError(f"Job {key} requests an unavailable resource: {item['resource']}")
        item["threads"] = _integer(item.get("threads", default_threads), "job threads", 1)
        if item["threads"] > cpu:
            raise ValueError(f"Job {key} exceeds the CPU budget.")
        item["ram_mib"] = _integer(item.get("ram_mib", resource.get("job_ram_mib", 1024)), "job RAM MiB", 1)
        jobs[key] = item
    if not jobs:
        raise ValueError("No Apollo jobs were scheduled.")
    # Topological validation also rejects absent dependencies before a fit starts.
    remaining = {key: set(item.get("depends_on", [])) for key, item in jobs.items()}
    while remaining:
        ready = {key for key, deps in remaining.items() if not deps}
        if not ready:
            raise ValueError(f"Unknown or cyclic dependencies for {', '.join(remaining)}")
        remaining = {key: deps - ready for key, deps in remaining.items() if key not in ready}
    for name in ("min_free_ram_mib", "min_free_vram_mib"):
        _integer(resource.get(name, 0), name, 0)
    return jobs


def _durable(path, value):
    write_json(path, value)
    with path.open("rb") as stream:
        os.fsync(stream)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _bound_identity(run):
    manifest = _read(run / "manifest.json")
    signature = digest(run / "manifest.json")
    if manifest.get("plan_sha256") and digest(run / "plan.json") != manifest["plan_sha256"]:
        raise ValueError("Apollo plan.json differs from the frozen manifest.")
    identity_path = run / ".scheduler" / "identity.json"
    previous = _read(identity_path)
    if previous is not None and previous != signature:
        raise ValueError("Apollo manifest changed; refusing incompatible checkpoints.")
    if previous is None:
        _durable(identity_path, signature)
    return manifest, signature


def _artifact(run, path):
    path = Path(path)
    path = (run / path).resolve()
    if not path.is_relative_to(run) or not path.is_file():
        raise ValueError(f"Missing or invalid Apollo checkpoint artifact: {path}")
    return {"path": str(path.relative_to(run)), "bytes": path.stat().st_size, "sha256": digest(path)}


def _verified(run, identifier, signature):
    receipt = _read(_metadata(run, identifier) / "receipt.json")
    if receipt is None:
        return None
    if receipt.get("job") != identifier or receipt.get("manifest_sha256") != signature or not receipt.get("artifacts"):
        raise ValueError(f"Incompatible Apollo receipt: {identifier}")
    for item in receipt["artifacts"]:
        if _artifact(run, item["path"]) != item:
            raise ValueError(f"Changed Apollo checkpoint evidence: {identifier}/{item['path']}")
    return receipt


def _bind_parent(parent):
    # Set the kernel death signal before importing numerical libraries. The
    # second check covers a supervisor that died while launching this child.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "Cannot bind Apollo worker lifetime to supervisor")
    if os.getppid() != parent:
        raise RuntimeError("Apollo supervisor exited before its worker started.")


def _worker(run, identifier, parent, threads, gpu, retry):
    _bind_parent(parent)
    metadata = _metadata(run, identifier)
    started = time.monotonic()
    with _lock(metadata / "job.lock"):
        try:
            manifest, signature = _bound_identity(run)
            job = next(job for job in manifest["jobs"] if job["id"] == identifier)
            if _verified(run, identifier, signature):
                return 0
            from .apollo_tasks import run_job

            def progress(update):
                message = update.get("message", update.get("stage", "Working")) if isinstance(update, dict) else str(update)
                stage = update.get("stage") if isinstance(update, dict) else None
                _event(run, message, job=identifier, stage=stage)
                print(f"{now()} {message}", flush=True)

            paths = run_job(run, job, threads=threads, device="cuda:0" if gpu else "cpu",
                            progress=progress, cancelled=lambda: _control(run)["mode"] == "stop")
            artifacts = [_artifact(run, path) for path in dict.fromkeys(paths)]
            if not artifacts:
                raise ValueError(f"Apollo job {identifier} returned no completed scientific artifacts.")
            receipt = {"job": identifier, "manifest_sha256": signature, "finished_at": now(),
                       "elapsed_seconds": time.monotonic() - started, "threads": threads,
                       "gpu_uuid": gpu or None, "artifacts": artifacts}
            _durable(metadata / "receipt.json", receipt)
            return 0
        except Exception as exc:
            _durable(metadata / "error.json", {"retry": retry, "at": now(), "error": f"{type(exc).__name__}: {exc}"})
            traceback.print_exc()
            return 1


def _control(run):
    return _read(run / ".scheduler" / "control.json", {"mode": "run", "retry": ""})


def launch(run_dir, *, resource_fd=None):
    """Start the supervisor in a new session, with open resource leases."""
    run = Path(run_dir).resolve()
    if not (run / "manifest.json").is_file():
        raise ValueError(f"Missing Apollo run manifest in {run}")
    current = status(run)
    if current.get("supervisor_alive"):
        if current["status"] not in {"paused", "stopped", "failed", "completed"}:
            return current
        # The old supervisor has published its terminal decision. Its lease
        # remains held only while it reaps final workers and exits.
        deadline = time.monotonic() + 5.
        while status(run)["supervisor_alive"] and time.monotonic() < deadline:
            time.sleep(.05)
    with ExitStack() as stack:
        leases = _leases(stack, run, resource_fd)
        log = stack.enter_context((run / "supervisor.log").open("ab"))
        p = subprocess.Popen([sys.executable, "-m", "validation_studio.apollo_scheduler",
                              "supervise", str(run), *map(str, leases)],
                             cwd=Path(__file__).resolve().parent.parent, stdin=subprocess.DEVNULL,
                             stdout=log, stderr=subprocess.STDOUT, pass_fds=leases, start_new_session=True)
        return {"status": "starting", "supervisor_pid": p.pid, "run": str(run)}


def control(run_dir, action):
    run = Path(run_dir).resolve()
    if action not in {"pause", "resume", "stop", "retry"} or not (run / "manifest.json").is_file():
        raise ValueError("Unknown Apollo control or run.")
    with _lock(run / ".scheduler" / "control.lock", wait=True):
        current = _control(run)
        current["mode"] = {"pause": "pause", "resume": "run", "stop": "stop", "retry": "run"}[action]
        if action == "retry":
            current["retry"] = uuid4().hex
        _durable(run / ".scheduler" / "control.json", current)
    _event(run, f"Requested {action}.")
    if action in {"resume", "retry"}:
        return launch(run)
    return status(run)


def status(run_dir):
    run = Path(run_dir).resolve()
    state = _read(run / "scheduler.json", {"status": "ready", "active": [], "counts": {}})
    state["run"] = str(run)
    token = state.get("process_start")
    alive = bool(token and _proc_start(state.get("supervisor_pid")) == token)
    state["supervisor_alive"] = alive
    if not alive and state["status"] in {"starting", "running", "pausing", "waiting_resources", "stopping"}:
        state["status"] = "interrupted"
    return state


def _eta(jobs, receipts, active, cpu, ngpu):
    comparable, arm_samples = defaultdict(list), defaultdict(list)
    for key, receipt in receipts.items():
        item = jobs[key]
        category = (item.get("kind"), item.get("model"), item["resource"], item["threads"])
        comparable[category].append(receipt["elapsed_seconds"])
        arm_samples[(category, item.get("arm"))].append(receipt["elapsed_seconds"])
    cpu_work = gpu_work = chain = 0.
    finish = {}
    remaining = {k for k in jobs if k not in receipts}
    total = len(remaining)
    unmeasured = 0
    while remaining:
        for key in tuple(remaining):
            item = jobs[key]
            deps = item.get("depends_on", [])
            if any(dep in remaining for dep in deps):
                continue
            category = (item.get("kind"), item.get("model"), item["resource"], item["threads"])
            history = arm_samples.get((category, item.get("arm"))) or comparable.get(category)
            if history:
                duration = max(0., statistics.median(history) - active.get(key, 0.))
            else:
                duration = 0.
                unmeasured += 1
            cpu_work += duration * item["threads"]
            if item["resource"] == "gpu":
                gpu_work += duration
            finish[key] = duration + max((finish.get(d, 0.) for d in deps), default=0.)
            chain = max(chain, finish[key])
            remaining.remove(key)
    estimate = round(max(chain, cpu_work / cpu, gpu_work / max(1, ngpu)), 1)
    return {"eta_seconds": None if total and unmeasured == total else estimate,
            "eta_unmeasured_jobs": unmeasured,
            "eta_scope": f"Comparable work only; {unmeasured} jobs of unmeasured types excluded"
                         if unmeasured else "All remaining jobs, projected from observed durations"}


def _start_job(run, item, assignment, retry):
    metadata = _metadata(run, item["id"])
    metadata.mkdir(parents=True, exist_ok=True)
    threads = item["threads"]
    gpu = assignment["uuid"] if assignment else ""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "OMP_NUM_THREADS": str(threads),
           "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
           "BLIS_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1", "OMP_MAX_ACTIVE_LEVELS": "1",
           "PYTHONUNBUFFERED": "1"}
    cmd = [sys.executable, "-m", "validation_studio.apollo_scheduler", "worker", str(run), item["id"],
           str(os.getpid()), str(threads), gpu, retry]
    with (metadata / "worker.log").open("ab") as log:
        process = subprocess.Popen(cmd, cwd=Path(__file__).resolve().parent.parent, env=env,
                                   stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    _event(run, f"Started {item['id']} on {gpu or 'CPU'} with {threads} threads.", job=item["id"],
           pid=process.pid, threads=threads, gpu_uuid=gpu or None)
    return {"process": process, "started": time.monotonic(), "gpu": assignment, "retry": retry}


def _stop(active):
    for worker in active.values():
        if worker["process"].poll() is None:
            try:
                os.killpg(worker["process"].pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + 3.
    for worker in active.values():
        proc = worker["process"]
        try:
            proc.wait(timeout=max(0., deadline-time.monotonic()))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()


def _loop(run, state, manifest, signature):
    from .apollo_hardware import available_memory_bytes, gpu_inventory, hardware_snapshot
    import psutil

    jobs = _layout(manifest)
    if manifest.get("plan_sha256"):
        from .apollo_tasks import validate_resume
        validate_resume(run)
        models = {arm["id"]: arm["model"] for arm in _read(run / "plan.json")["arms"]}
        for job in jobs.values():
            job["model"] = models.get(job.get("arm"))
    resource = manifest["resources"]
    budget = resource["cpu_budget"]
    hardware = hardware_snapshot(run)
    logical = hardware["cpu"]["logical"]
    if budget > logical:
        raise ValueError(f"CPU budget {budget} exceeds {logical} available logical processors.")
    requested = set(resource.get("gpus", []))
    initial_ram = hardware["memory"]["available_bytes"] // (1024**2)
    reserve = resource.get("min_free_ram_mib", 512)
    if any(item["ram_mib"] + reserve > initial_ram for item in jobs.values()):
        raise ValueError(f"Insufficient available RAM for requested job reservation and margin ({initial_ram} MiB available).")
    active, failures, receipts = {}, {}, {}
    started = time.monotonic()
    for key in jobs:
        receipt = _verified(run, key, signature)
        if receipt:
            receipts[key] = receipt
        else:
            problem = _read(_metadata(run, key) / "error.json")
            if problem:
                failures[key] = problem
    last_gpu_poll = -float("inf")
    gpus = {}
    known_uuids = {int(index): uuid for index, uuid in resource.get("gpu_uuids", {}).items()}
    cpu_previous = {}
    last_tick = started
    try:
        while True:
            clock = time.monotonic()
            command = _control(run)
            mode = command["mode"]
            if mode == "stop" and active:
                _stop(active)
                for key in list(active):
                    receipt = _read(_metadata(run, key) / "receipt.json")
                    if receipt and receipt["manifest_sha256"] == signature:
                        receipts[key] = receipt
                    else:
                        # An explicit stop interrupts a job; it is eligible to resume.
                        (_metadata(run, key) / "error.json").unlink(missing_ok=True)
                active.clear()
            for key, worker in list(active.items()):
                code = worker["process"].poll()
                if code is None:
                    continue
                del active[key]
                receipt = _read(_metadata(run, key) / "receipt.json")
                if code == 0 and receipt and receipt["manifest_sha256"] == signature:
                    receipts[key] = receipt
                    _event(run, f"Completed {key} in {receipt['elapsed_seconds']:.1f} seconds.", job=key)
                else:
                    problem = _read(_metadata(run, key) / "error.json")
                    if not problem or problem.get("retry") != worker["retry"]:
                        problem = {"retry": worker["retry"], "error": f"Worker exited {code}. See {_metadata(run, key) / 'worker.log'}."}
                        _durable(_metadata(run, key) / "error.json", problem)
                    _event(run, problem["error"], job=key, level="error")
                    failures[key] = problem
            failures = {k: f for k, f in failures.items() if f["retry"] == command["retry"]}
            ready = [item for key, item in jobs.items() if key not in receipts and key not in failures and key not in active
                     and all(dep in receipts for dep in item.get("depends_on", []))]
            if requested and mode == "run" and (ready or active) and clock-last_gpu_poll >= 2.:
                inventory = gpu_inventory()
                gpus = {row["index"]: row for row in inventory if row["index"] in requested}
                missing = requested - gpus.keys()
                if missing:
                    raise RuntimeError(f"Selected GPU(s) disappeared or are inaccessible: {sorted(missing)}. CPU fallback requires a separate explicit CPU plan.")
                for index, row in gpus.items():
                    if known_uuids.setdefault(index, row["uuid"]) != row["uuid"]:
                        raise RuntimeError(f"GPU {index} differs from the physical UUID reserved for this run.")
                    if row["total_mib"] < resource.get("min_free_vram_mib", 2048):
                        raise ValueError(f"GPU {index} cannot satisfy the minimum VRAM reservation.")
                last_gpu_poll = clock
            available = min(initial_ram, available_memory_bytes() // (1024**2))
            free_cpu = budget - sum(jobs[k]["threads"] for k in active)
            free_ram = min(available, initial_ram - sum(jobs[k]["ram_mib"] for k in active)) - reserve
            used_gpu = {worker["gpu"]["index"] for worker in active.values() if worker["gpu"]}
            eligible = [row for i, row in sorted(gpus.items()) if i not in used_gpu
                        and row["free_mib"] >= resource.get("min_free_vram_mib", 2048)]
            if mode == "run":
                for item in sorted(ready, key=lambda item: item["resource"] != "gpu"):
                    if item["threads"] > free_cpu or item["ram_mib"] > free_ram:
                        continue
                    if item["resource"] == "gpu" and not eligible:
                        continue
                    assignment = eligible.pop(0) if item["resource"] == "gpu" else None
                    active[item["id"]] = _start_job(run, item, assignment, command["retry"])
                    free_cpu -= item["threads"]
                    free_ram -= item["ram_mib"]
            active_rows, cpu_current, cpu_delta = [], {}, 0.
            for key, worker in active.items():
                proc = worker["process"]
                gpu = worker["gpu"]
                try:
                    cs = psutil.Process(proc.pid).cpu_times()
                    cpu_current[key] = cs.user + cs.system
                    if key in cpu_previous:
                        cpu_delta += max(0., cpu_current[key]-cpu_previous[key])
                except psutil.Error:
                    pass
                active_rows.append({"id": key, "kind": jobs[key].get("kind"), "fold": jobs[key].get("fold"),
                                    "arm": jobs[key].get("arm"), "pid": proc.pid, "threads": jobs[key]["threads"],
                                    "gpu_index": gpu["index"] if gpu else None, "gpu_uuid": gpu["uuid"] if gpu else None,
                                    "elapsed_seconds": round(max(0., clock-worker["started"]), 1)})
            cpu_previous = cpu_current
            cpu_percent = min(100., 100.*cpu_delta/(budget * max(.001, clock-last_tick)))
            last_tick = clock
            phase = {"pause": "pausing" if active else "paused", "stop": "stopped"}.get(mode, "running")
            if mode == "run" and not active:
                phase = ("completed" if len(receipts) == len(jobs) else "failed" if not ready else "waiting_resources")
            state.update(status=phase, elapsed_seconds=round(state["prior_session_seconds"]+clock-started, 1), active=active_rows,
                         completed_folds=sum(jobs[k].get("kind") == "fold" for k in receipts),
                         total_folds=sum(item.get("kind") == "fold" for item in jobs.values()),
                         counts={"completed": len(receipts), "running": len(active), "failed": len(failures),
                                 "pending": len(jobs)-len(receipts)-len(active)-len(failures)},
                         failed_jobs={k: v["error"] for k, v in failures.items()},
                         cpu_percent_of_budget=round(cpu_percent, 1), available_ram_mib=available, gpus=list(gpus.values()),
                         updated_at=now(),
                         **_eta(jobs, receipts, {r["id"]: r["elapsed_seconds"] for r in active_rows}, budget, len(requested)))
            if phase == "waiting_resources":
                state["waiting_reason"] = f"Waiting for required resources. Available to schedule: {free_cpu} CPU threads, {max(0,free_ram)} MiB RAM and {len(eligible)} GPUs above the free-VRAM threshold."
            else:
                state.pop("waiting_reason", None)
            if phase in {"stopped", "paused", "completed", "failed"}:
                # Serialize the terminal decision with concurrent resume/retry.
                with _lock(run / ".scheduler" / "control.lock", wait=True):
                    if _control(run) != command:
                        continue
                    write_json(run / "scheduler.json", state)
                    _event(run, f"Scheduler {phase}.", counts=state["counts"])
                return 1 if phase == "failed" else 0
            write_json(run / "scheduler.json", state)
            time.sleep(.5)
    finally:
        _stop(active)


def supervise(run_dir, lease_fds=()):
    run = Path(run_dir).resolve()
    with ExitStack() as stack:
        if lease_fds:
            for fd in lease_fds:
                stack.enter_context(os.fdopen(fd, "r+"))
        else:
            _leases(stack, run)
        prior = _read(run / "scheduler.json", {})
        state = {"status": "starting", "supervisor_pid": os.getpid(), "process_start": _proc_start(os.getpid()),
                 "prior_session_seconds": prior.get("elapsed_seconds", prior.get("prior_session_seconds", 0)),
                 "started_at": prior.get("started_at", now()), "session_started_at": now()}
        write_json(run / "scheduler.json", state)
        try:
            manifest, signature = _bound_identity(run)
            return _loop(run, state, manifest, signature)
        except Exception as exc:
            state.update(status="failed", error=f"{type(exc).__name__}: {exc}", active=[], updated_at=now())
            write_json(run / "scheduler.json", state)
            _event(run, state["error"], level="error")
            return 1


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("mode", choices=("supervise", "worker"))
    parser.add_argument("run", type=Path)
    parser.add_argument("params", nargs="*")
    args = parser.parse_args()
    if args.mode == "supervise":
        sys.exit(supervise(args.run, [int(fd) for fd in args.params]))
    job_id, parent_pid, requested_threads, gpu_uuid, generation = args.params
    sys.exit(_worker(args.run, job_id, int(parent_pid), int(requested_threads), gpu_uuid, generation))
