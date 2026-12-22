"""Detached, SSH-friendly control of the Apollo experiment backend."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import uuid

from .runtime import now, read_json, write_json


ROOT = Path(__file__).resolve().parent.parent
SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")


def _positive(raw):
    number = int(raw)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def _indices(raw):
    try:
        indices = [int(item) for item in raw.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("use comma-separated physical GPU indices, e.g. 0,1,2,3") from exc
    if not indices or min(indices) < 0 or len(set(indices)) != len(indices):
        raise argparse.ArgumentTypeError("GPU indices must be distinct and non-negative")
    return indices


def _parser():
    parser = argparse.ArgumentParser(prog="./apollo.sh", description=__doc__)
    parser.add_argument("--workspace", type=Path, metavar="DIR", help="state/cache directory (default $APOLLO_HOME or .apollo-work)")
    subs = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    doctor = subs.add_parser("doctor", help="inspect this allocation, driver and installed packages")
    doctor.add_argument("--probe", action="store_true", help="run a real XGBoost fit per visible GPU")
    doctor.add_argument("--json", action="store_true")
    bench = subs.add_parser("benchmark", help="measure matched fixed fits and independent-fit throughput")
    bench.add_argument("--data", type=Path, required=True)
    bench.add_argument("--output", type=Path)
    bench.add_argument("--trees", type=_indices, default=[32, 128])
    bench.add_argument("--repeats", type=_positive, default=2)
    bench.add_argument("--max-windows", type=int, default=20000, help="maximum benchmark windows, 0 for all")
    bench.add_argument("--measure-cv", action="store_true")
    bench.add_argument("--detach", action="store_true", help="continue a benchmark after SSH disconnect")
    start = subs.add_parser("start", help="submit a new run and return immediately")
    start.add_argument("--preset", choices=["quick","loao","full"], default="quick", type=str.lower)
    start.add_argument("--data", type=Path, help="revised CSV or repository source (default last source, then current repository)")
    start.add_argument("--experiments", help="comma-separated Workbench stage IDs (default all 18 paper comparisons)")
    start.add_argument("--threads-per-job", type=_positive)
    start.add_argument("--job-ram-mib", type=_positive, default=4096, help="RAM reservation per scientific worker")
    start.add_argument("--min-free-ram-mib", type=_positive, default=1024)
    start.add_argument("--min-free-vram-mib", type=_positive, default=2048)
    start.add_argument("--trials", type=_positive, default=12, help="Optuna trials per study in FULL")
    start.add_argument("--inner-splits", type=_positive, default=3, help="animal-grouped inner splits in FULL")
    for cmd in (bench, start):
        cmd.add_argument("--cpu-budget", type=_positive, help="maximum shared logical CPU budget")
        group = cmd.add_mutually_exclusive_group()
        group.add_argument("--gpus", type=_indices, help="physical indices, e.g. 0,1,2,3 (default all visible)")
        group.add_argument("--cpu-only", action="store_true", help="explicitly run CPU XGBoost")
    descriptions = {"status":"show active jobs, folds and ETA", "logs":"read preparation and worker logs",
                    "pause":"drain active jobs and stop dispatch", "resume":"resume from verified results",
                    "retry":"rerun failed jobs and continue", "stop":"interrupt running jobs at once",
                    "export":"verify and export scientific deliverables"}
    for name, help_text in descriptions.items():
        cmd = subs.add_parser(name, help=help_text)
        cmd.add_argument("--run", metavar="ID", help="defaults to the last submitted run")
        if name == "status":
            cmd.add_argument("--json", action="store_true")
            cmd.add_argument("--all", action="store_true")
        elif name == "logs":
            cmd.add_argument("--follow", "-f", action="store_true")
            cmd.add_argument("--lines", "-n", type=_positive, default=35)
            cmd.add_argument("--job", metavar="ID", help="show detailed process output for a single job")
        elif name == "export":
            cmd.add_argument("--output", type=Path, help="copy verified results to a new directory")
    internal = subs.add_parser("_prepare")
    internal.add_argument("run_dir", type=Path)
    internal.add_argument("resource_fd", type=int)
    parser.epilog = "Install the isolated GPU environment with ./apollo.sh setup."
    return parser


def _run_dir(home, run_id=None):
    if run_id is None:
        run_id = read_json(home / "latest.json", {}).get("id")
    if not run_id or not SAFE_ID.fullmatch(run_id):
        raise ValueError("No valid run selected. Use start, or specify --run ID.")
    directory = home / "runs" / run_id
    if not directory.is_dir():
        raise ValueError(f"Unknown run {run_id}")
    return directory


@contextmanager
def _lock(path):
    with path.open("a+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def _machine_key(hardware):
    cpu = hardware["cpu"]
    # A recommendation applies only to the host/allocation used by its benchmark.
    return {"host": os.uname().nodename, "logical": cpu["logical"],
            "affinity": cpu.get("affinity"), "gpus": [g.get("uuid") for g in hardware["gpus"]]}


def _resources(args, hardware, home):
    logical = int(hardware["cpu"]["logical"])
    budget = args.cpu_budget or logical
    if budget > logical:
        raise ValueError(f"--cpu-budget {budget} exceeds the {logical} processors available in this allocation")
    visible = {int(g["index"]): g for g in hardware["gpus"]}
    gpus = [] if args.cpu_only else (args.gpus if args.gpus is not None else list(visible))
    if not args.cpu_only and not gpus:
        raise ValueError("No visible NVIDIA GPU. Check './apollo.sh doctor --probe', or select --cpu-only explicitly.")
    if len(gpus) > budget:
        raise ValueError("Reserve at least one CPU thread per selected GPU, or select fewer GPU indices.")
    if any(index not in visible for index in gpus):
        raise ValueError(f"Requested GPU is unavailable. Visible physical indices: {list(visible)}")
    tuning = read_json(home / "benchmark-defaults.json", {})
    threads = args.threads_per_job
    policy = "command line"
    if threads is None and tuning.get("machine") == _machine_key(hardware) and tuning.get("cpu_budget") == budget and tuning.get("gpu_indices") == gpus:
        measured = tuning.get("recommended_threads_per_job")
        if isinstance(measured, int) and measured > 0:
            threads = min(measured, max(1, budget // max(1, len(gpus))))
        policy = "local throughput benchmark"
    if threads is None:
        threads = max(1, min(8, budget // max(1, len(gpus))))
        policy = "initial cap pending local benchmark"
    if not 1 <= threads <= min(256, budget):
        raise ValueError("--threads-per-job exceeds the CPU budget or Studio limit (256)")
    return {"cpu_budget": budget, "threads_per_job": threads, "gpus": gpus,
            "gpu_uuids": {str(i): visible[i]["uuid"] for i in gpus}, "thread_policy": policy,
            "min_free_vram_mib": args.min_free_vram_mib, "min_free_ram_mib": args.min_free_ram_mib,
            "job_ram_mib": args.job_ram_mib}


def _launch_preparer(directory, resource):
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                 "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[name] = "1"
    with (directory / "preparation.log").open("ab", buffering=0) as output:
        proc = subprocess.Popen([sys.executable, "-m", __package__ + ".apollo", "_prepare",
                                str(directory), str(resource.fileno())], cwd=ROOT,
                                stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                                env=env, start_new_session=True,
                                pass_fds=(resource.fileno(),))
    return proc.pid


def _workspace_lease(runs):
    stream = (runs / ".apollo-resource.lock").open("a+b")
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        stream.close()
        raise ValueError("An Apollo run owns this workspace's allocation. Use status, pause or stop first.") from exc
    return stream


def _start(home, args):
    from .apollo_hardware import hardware_snapshot
    runs = home / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    with _workspace_lease(runs) as lease:
        hardware = hardware_snapshot(home)
        resources = _resources(args, hardware, home)
        latest = read_json(home / "latest.json", {})
        source = (args.data or Path(latest.get("source") or ROOT)).resolve(strict=True)
        from .paper_plan import PAPER_IDS
        from .workbench import checked_options
        experiments = [part.strip() for part in args.experiments.split(",")] if args.experiments else list(PAPER_IDS)
        if not set(experiments) <= set(PAPER_IDS):
            raise ValueError("Select one-second paper experiments from: " + ", ".join(PAPER_IDS))
        checked_options({"experiment_ids": experiments, "trials": args.trials, "inner_splits": args.inner_splits})
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:10]
        directory = runs / run_id
        directory.mkdir()
        submission = {"id": run_id, "created_at": now(), "source": str(source), "preset": args.preset,
                      "experiments": experiments, "trials": args.trials, "inner_splits": args.inner_splits,
                      "resources": resources, "hardware": hardware}
        write_json(directory / "submission.json", submission)
        with _lock(directory / ".handoff.lock"):
            pid = _launch_preparer(directory, lease)
            write_json(directory / "preparation.json", {"status": "preparing", "pid": pid, "process_start": _process_start(pid), "started_at": now()})
            write_json(home / "latest.json", {"id": run_id, "source": str(source)})
    print(f"Submitted {run_id} ({args.preset.upper()})  {directory}")
    print(f"CPU budget {resources['cpu_budget']}, {resources['threads_per_job']} threads/job ({resources['thread_policy']}); "
          f"GPU allocation {resources['gpus'] or 'CPU-only'}. Follow with ./apollo.sh logs --follow.")


def _prepare(directory, fd):
    from .apollo_tasks import prepare_plan
    from . import apollo_scheduler
    request = read_json(directory / "submission.json")
    resources = request["resources"]
    home = directory.parent.parent
    lease = os.fdopen(fd, "ab")
    def progress(update):
        if read_json(directory / "prepare-control.json", {}).get("action") == "stop":
            raise InterruptedError("Stopped during preparation")
        print(now(), update.get("message", update) if isinstance(update, dict) else update, flush=True)
    try:
        with _lock(directory / ".handoff.lock"):
            state = read_json(directory / "preparation.json", {})
        if resources["gpus"]:
            from concurrent.futures import ThreadPoolExecutor
            from .apollo_hardware import gpu_inventory, probe_device
            cards = {gpu["index"]: gpu for gpu in gpu_inventory()}
            selected = []
            for index in resources["gpus"]:
                if index not in cards or cards[index]["uuid"] != resources["gpu_uuids"][str(index)]:
                    raise RuntimeError(f"Assigned GPU {index} changed since submission. Check the device allocation.")
                card = cards[index]
                if card["free_mib"] < resources["min_free_vram_mib"]:
                    raise RuntimeError(f"GPU {index} has {card['free_mib']} MiB free before the CUDA fit probe; "
                                       f"need {resources['min_free_vram_mib']} MiB. Retry when the allocation is available.")
                selected.append(card)
            progress(f"Verifying XGBoost CUDA fits on {len(selected)} allocated GPUs.")
            with ThreadPoolExecutor(max_workers=min(len(selected), resources["cpu_budget"])) as executor:
                probes = list(executor.map(probe_device, selected))
        else:
            probes = []
        progress("Preparing verified source data and frozen workbench plan.")
        if (directory / "manifest.json").exists() or (directory / "outputs").exists() or (directory / "scheduler.json").exists():
            raise ValueError("This run already has execution evidence. Resume its saved manifest.")
        # A killed preparer may have published plan.json just before its manifest.
        # No job can run without the manifest. Preserve the unpublished plan and
        # publish a fresh plan from the immutable submission with the workspace lease.
        with tempfile.TemporaryDirectory(prefix=".preparing-", dir=directory) as staging:
            plan = prepare_plan(Path(staging), Path(request["source"]), request["preset"],
                                experiment_ids=request["experiments"], threads=resources["threads_per_job"],
                                trials=request["trials"], inner_splits=request["inner_splits"],
                                xgboost_device="cuda" if resources["gpus"] else "cpu", cache_dir=home / "cache",
                                preparation_threads=resources["cpu_budget"], progress=progress)
            plan_path = directory / "plan.json"
            if plan_path.exists():
                plan_path.rename(directory / f"unpublished-plan-{uuid.uuid4().hex}.json")
            os.replace(Path(staging) / "plan.json", plan_path)
        with _lock(directory / ".handoff.lock"):
            write_json(directory / "manifest.json", {**plan, "run_id": directory.name, "prepared_at": now(),
                       "resources": resources, "hardware": request["hardware"], "gpu_probes": probes})
            action = read_json(directory / "prepare-control.json", {}).get("action")
            if action not in {"pause","stop"}:
                apollo_scheduler.launch(directory, resource_fd=lease.fileno())
                final = "submitted"
            else:
                final = {"pause":"paused","stop":"stopped"}[action]
            write_json(directory / "preparation.json", {**state, "status": final, "finished_at": now()})
            print(now(), final, flush=True)
        return 0
    except Exception as exc:
        with _lock(directory / ".handoff.lock"):
            state = read_json(directory / "preparation.json", {})
            final = "stopped" if isinstance(exc, InterruptedError) else "failed"
            write_json(directory / "preparation.json", {**state,"status":final,"error":str(exc),"finished_at":now()})
        print(now(), type(exc).__name__, str(exc), file=sys.stderr, flush=True)
        return 1
    finally:
        lease.close()


def _process_start(pid):
    if not isinstance(pid, int) or pid < 1:
        return None
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return fields[19] if fields[0] != "Z" else None
    except (OSError, IndexError):
        return None


def _preparation_state(directory):
    prep = read_json(directory / "preparation.json", {"status": "unknown"})
    if prep.get("status") == "preparing":
        token = prep.get("process_start")
        if not token or _process_start(prep.get("pid")) != token:
            prep = {**prep, "status":"interrupted", "error":"Preparation process exited before it published a plan"}
        else:
            action = read_json(directory / "prepare-control.json", {}).get("action")
            if action in {"pause","stop"}:
                prep = {**prep, "status": "pausing" if action == "pause" else "stopping"}
    return prep


def _status(directory):
    from . import apollo_scheduler
    prep = _preparation_state(directory)
    if not (directory / "manifest.json").is_file() or (prep.get("status") != "submitted" and not (directory / "scheduler.json").is_file()):
        return {"run_id": directory.name, "phase": "preparation", **prep}
    return {"run_id": directory.name, **apollo_scheduler.status(directory)}


def _control(directory, action):
    from . import apollo_scheduler
    with _lock(directory / ".handoff.lock"):
        if (directory / "manifest.json").is_file():
            return apollo_scheduler.control(directory, action)
        state = _preparation_state(directory)
        if action in {"stop","pause"}:
            write_json(directory / "prepare-control.json", {"action": action})
            return _preparation_state(directory)
        if state.get("status") in {"preparing","pausing","stopping"}:
            write_json(directory / "prepare-control.json", {"action": "run"})
            return _preparation_state(directory)
        with _workspace_lease(directory.parent) as lease:
            write_json(directory / "prepare-control.json", {"action": "run"})
            pid = _launch_preparer(directory, lease)
            write_json(directory / "preparation.json", {"status":"preparing", "pid":pid, "process_start":_process_start(pid), "started_at":now()})
    return _preparation_state(directory)


def _duration(seconds):
    if seconds is None:
        return "pending timing evidence"
    minutes, sec = divmod(max(0, int(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{sec:02d}"


def _print_status(info):
    print(f"{info['run_id']}  {str(info['status']).upper()}")
    if info.get("phase") == "preparation":
        if info.get("error"):
            print(info["error"])
        print("Preparation log: ./apollo.sh logs --run", info["run_id"])
        return
    counts = info.get("counts", {})
    print("Jobs:", "  ".join(f"{key}={value}" for key, value in counts.items()))
    if "completed_folds" in info:
        print(f"Outer folds: {info['completed_folds']}/{info['total_folds']}")
    print("Elapsed:", _duration(info.get("elapsed_seconds")), " ETA:", _duration(info.get("eta_seconds")))
    if info.get("eta_scope") and info.get("eta_unmeasured_jobs"):
        print(f"ETA scope: {info['eta_scope']} ({info['eta_unmeasured_jobs']} jobs without comparable timings).")
    if info.get("cpu_percent_of_budget") is not None:
        print(f"Workers use {info['cpu_percent_of_budget']:.1f}% of the CPU budget. Available RAM: {info.get('available_ram_mib', '?')} MiB.")
    for gpu in info.get("gpus", []):
        print(f"GPU {gpu['index']}  {gpu.get('name','')}  {gpu.get('utilization_percent','?')}%  {gpu.get('free_mib','?')} MiB free")
    for active in info.get("active", []):
        print(f"  {active['id']}  PID {active.get('pid')}  threads {active['threads']}  "
              f"GPU {active.get('gpu_index') if active.get('gpu_index') is not None else '-'}  {_duration(active.get('elapsed_seconds'))}")
    for field in ("waiting_reason","error","failed_jobs"):
        if info.get(field):
            print(field, info[field])


def _logs(directory, args):
    if args.job and not SAFE_ID.fullmatch(args.job):
        raise ValueError("Invalid job ID")
    if args.job:
        manifest = read_json(directory / "manifest.json", {})
        if args.job not in {j["id"] for j in manifest.get("jobs", [])}:
            raise ValueError("Unknown job ID for this run")
        paths = [directory / ".scheduler" / "jobs" / args.job / "worker.log"]
    else:
        paths = [directory / "preparation.log", directory / "supervisor.log", directory / "events.jsonl"]
    positions = {}

    def show():
        for path in paths:
            if not path.is_file():
                continue
            with path.open("rb") as stream:
                if path in positions:
                    stream.seek(positions[path])
                    lines = stream.readlines()
                else:
                    size = stream.seek(0, 2)
                    stream.seek(max(0, size - 512 * 1024))
                    if stream.tell():
                        stream.readline()
                    lines = stream.readlines()[-args.lines:]
                positions[path] = stream.tell()
            for line in lines:
                value = line.decode(errors="replace").rstrip()
                if path.suffix == ".jsonl":
                    try:
                        event = json.loads(value)
                        value = " ".join(str(event.get(key) or "") for key in ("at","job","message")).strip()
                    except ValueError:
                        pass
                print(value, flush=True)
    while True:
        show()
        if not args.follow:
            return
        if _status(directory)["status"] in {"completed","paused","failed","stopped","interrupted"}:
            show()
            return
        time.sleep(.7)


def _benchmark(home, args):
    from .apollo_benchmark import run_benchmark
    from .apollo_hardware import hardware_snapshot
    home.mkdir(parents=True, exist_ok=True)
    machine = hardware_snapshot(home)
    budget = args.cpu_budget or machine["cpu"]["logical"]
    cards = [] if args.cpu_only else (args.gpus if args.gpus is not None else [g["index"] for g in machine["gpus"]])
    visible = {g["index"] for g in machine["gpus"]}
    if not args.cpu_only and (not cards or not set(cards) <= visible):
        raise ValueError(f"Requested GPUs are unavailable (visible: {sorted(visible)}). Select --cpu-only to benchmark only CPUs.")
    if not 1 <= budget <= machine["cpu"]["logical"] or len(cards) > budget or min(args.trees) < 1 or args.max_windows < 0:
        raise ValueError("Benchmark requires a valid CPU budget, at least one CPU per active GPU and positive tree counts.")
    out = args.output or home / "benchmarks" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:6])
    out = out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.detach:
        command = [sys.executable, "-m", "validation_studio.apollo", "--workspace", str(home), "benchmark",
                   "--data", str(args.data.resolve(strict=True)), "--output", str(out), "--cpu-budget", str(budget),
                   "--trees", ",".join(map(str,args.trees)), "--repeats", str(args.repeats), "--max-windows", str(args.max_windows)]
        command += ["--gpus", ",".join(map(str,cards))] if cards else ["--cpu-only"]
        if args.measure_cv:
            command.append("--measure-cv")
        console = out.parent / (out.name + ".console.log")
        with console.open("xb") as log:
            proc = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True, env={**os.environ,"PYTHONUNBUFFERED":"1"})
        print(f"Benchmark submitted, PID {proc.pid}. Console: {console}. Results: {out}.")
        return
    (home / "runs").mkdir(exist_ok=True)
    from threadpoolctl import threadpool_limits
    with _workspace_lease(home / "runs"), threadpool_limits(limits=1, user_api="blas"):
        summary = run_benchmark(args.data.resolve(strict=True), out, cpu_budget=budget, gpus=cards, trees=args.trees,
                                repeats=args.repeats, max_windows=args.max_windows, measure_cv=args.measure_cv)
        threads = summary.get("recommended_threads_per_job")
        if summary.get("complete") and isinstance(threads, int) and 1 <= threads <= budget:
            write_json(home / "benchmark-defaults.json", {"machine":_machine_key(machine), "cpu_budget":budget,
                       "gpu_indices":cards,"recommended_threads_per_job":threads,"benchmark":str(out / "benchmark.json")})
    print(f"Benchmark: {out / 'benchmark.json'}\nProfiles: {out / 'throughput.csv'}\nRecommended threads per job: {threads}")
    if not cards:
        print("No GPU fit requested or available in this benchmark. Measurements are CPU-only.")


def main(argv=None):
    args = _parser().parse_args(argv)
    home = (args.workspace or Path(os.environ.get("APOLLO_HOME", str(ROOT / ".apollo-work")))).expanduser().resolve()
    try:
        if args.command == "_prepare":
            return _prepare(args.run_dir, args.resource_fd)
        if args.command == "doctor":
            from .apollo_hardware import doctor
            report = doctor(home, probe=args.probe)
            if args.json:
                print(json.dumps(report, indent=2))
            else:
                cpu, mem, disk = report["cpu"], report["memory"], report["disk"]
                print(f"{report['hostname']}  Python {report['python']}  {report['python_executable']}")
                print(f"{cpu['logical']} usable logical CPUs, {cpu.get('physical') or 'unknown'} visible physical cores, "
                      f"{mem['available_bytes']/2**30:.1f} GiB RAM available, {disk['free_bytes']/2**30:.1f} GiB disk free")
                for card in report["gpus"]:
                    print(f"GPU {card['index']}  {card['name']}  {card['uuid']}  {card['free_mib']} MiB free, driver {card.get('driver')}")
                for check in report["probes"]:
                    print("Verified XGBoost GPU fit:", json.dumps(check))
                for error in report["errors"]:
                    print(error)
            return int(args.probe and not report["gpu_ready"])
        if args.command == "benchmark":
            _benchmark(home, args)
        elif args.command == "start":
            _start(home, args)
        elif args.command == "status" and args.all:
            rows = [_status(p) for p in sorted((home / "runs").glob("*")) if p.is_dir() and (p / "submission.json").is_file()]
            if args.json:
                print(json.dumps(rows, indent=2))
            else:
                for status in rows:
                    _print_status(status)
                if not rows:
                    print("No runs in this workspace.")
        else:
            directory = _run_dir(home, args.run)
            if args.command == "logs":
                _logs(directory, args)
            elif args.command == "status":
                status = _status(directory)
                if args.json:
                    print(json.dumps(status, indent=2))
                else:
                    _print_status(status)
            elif args.command == "export":
                from .apollo_tasks import export_run
                print(export_run(directory, args.output))
            else:
                result = _control(directory, args.command)
                print(f"{args.command.capitalize()} requested for {directory.name}.")
                if result and result.get("status") == "starting":
                    print(f"Supervisor starting, PID {result['supervisor_pid']}.")
                else:
                    _print_status(_status(directory))
        return 0
    except KeyboardInterrupt:
        return 130
    except (ValueError, OSError, RuntimeError, ImportError) as error:
        print(f"Apollo: {error}", file=sys.stderr)
        if isinstance(error, ImportError):
            print("Install the isolated environment with ./apollo.sh setup", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
