"""Matched CPU/GPU fit throughput on verified one-second Studio features."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
from statistics import geometric_mean
import subprocess
import sys
import tempfile
from time import monotonic, sleep


def _matrix_digest(array):
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def _prepare(data, directory, budget, limit):
    import numpy as np
    from scripts.magnetometer_trial import revision_config
    from . import engine
    from .features import extract_features
    from .screening import select_screening_animals
    from .runtime import write_json
    from .source_identity import verified_digest

    config = revision_config(budget)
    started = monotonic()
    frame, audit = engine._prepare(data, config)
    if not audit["ok"]:
        raise ValueError(f"Revision CSV failed its Studio audit: {audit['errors']}")
    if verified_digest(data) != audit["file_info"]["sha256"]:
        raise ValueError("Source CSV changed while preparing the benchmark.")
    read_seconds = monotonic() - started
    config = audit["config"]
    heldout = select_screening_animals(audit)
    mask = frame["_animal"].isin(heldout)
    parts = {}
    started = monotonic()
    for split, rows in (("train", frame.loc[~mask]), ("test", frame.loc[mask])):
        batch = extract_features(rows, config, training=split == "train")
        engine._verify_feature_isolation(rows, batch, config)
        n = len(batch.y)
        if not n:
            raise ValueError(f"No eligible windows in the {split} partition.")
        # Cap each side separately, without observing held-out labels or scores.
        indices = np.linspace(0, n - 1, min(n, limit), dtype=np.int64) if limit else np.arange(n)
        x = batch.X.iloc[indices].to_numpy(dtype=np.float64)
        y = np.asarray(batch.y[indices], dtype=str)
        np.save(directory / f"{split}_x.npy", x, allow_pickle=False)
        np.save(directory / f"{split}_y.npy", y, allow_pickle=False)
        keys = batch.meta.iloc[indices][["raw_start_row", "raw_end_row"]].to_numpy(dtype=np.int64)
        parts[split] = {"available_windows": n, "measured_windows": len(y), "row_keys_sha256": _matrix_digest(keys),
                        "matrix_sha256": _matrix_digest(x), "animals": sorted(set(rows["_animal"]))}
        names = list(batch.X.columns)
        if split == "train":
            columns = names
            classes = sorted(set(y))
        elif names != columns:
            raise ValueError("Train and held-out feature column order differs.")
    if len(classes) < 2:
        raise ValueError("Benchmark training windows require at least two observed behaviors. Increase --max-windows.")
    write_json(directory / "settings.json", {"config": config, "columns": columns, "classes": classes})
    return {"source_sha256": audit["file_info"]["sha256"], "source_rows": len(frame), "feature_count": len(columns),
            "holdout": heldout, "partitions": parts, "sampling": "Deterministic evenly spaced indices per partition",
            "audit_seconds": read_seconds, "feature_and_matrix_seconds": monotonic() - started}


def _worker(directory, prefix, model, trees, threads, device, fits):
    import numpy as np
    import pandas as pd
    from time import process_time
    from sklearn.metrics import accuracy_score, f1_score
    from . import engine
    from .apollo_hardware import verify_xgboost_device
    from .features import FeatureBatch
    from .runtime import read_json, write_json
    from .screening import FIXED_PARAMS

    settings = read_json(directory / "settings.json")
    config = settings["config"]
    config["tuning"]["threads"] = threads
    def matrix(split):
        arr = np.load(directory / f"{split}_x.npy", mmap_mode="r", allow_pickle=False)
        return pd.DataFrame(arr, columns=settings["columns"], copy=False)
    labels = np.load(directory / "train_y.npy", allow_pickle=False)
    batch = FeatureBatch(matrix("train"), labels, pd.DataFrame(index=range(len(labels))), {})
    test = matrix("test")
    truth = np.load(directory / "test_y.npy", allow_pickle=False)
    classes = settings["classes"]
    params = {**FIXED_PARAMS[model], "n_estimators": trees}
    fit_seconds, intervals = [], []
    if device.startswith("cuda"):
        # Pinning happens before this process imports XGBoost. Wait for peers so
        # a small first fit cannot finish while the other GPUs are still starting.
        trigger = directory / (prefix.rsplit("-", 1)[0] + ".start")
        (directory / (prefix + ".ready")).touch()
        deadline = monotonic() + 300
        while not trigger.exists():
            if monotonic() >= deadline:
                raise RuntimeError("Timed out waiting for benchmark peer processes")
            sleep(.02)
    started_cpu = process_time()
    for i in range(fits):
        start = monotonic()
        bundle = engine._fit(batch, model, params, config, config["validation"]["seed"], device=device)
        end = monotonic()
        intervals.append((start, end))
        fit_seconds.append(end - start)
        if model == "xgboost":
            verified = verify_xgboost_device(bundle["model"], device)
        else:
            verified = {"actual_device": "cpu", "estimator": type(bundle["model"]).__name__}
        predicted, probs = engine._predict(bundle, test, classes)
        if i == 0:
            np.savez(directory / (prefix + ".npz"), labels=np.asarray(predicted, dtype=str),
                     probabilities=probs, truth=truth, classes=np.asarray(classes, dtype=str))
    performance = {"accuracy": accuracy_score(truth, predicted),
                   "macro_f1": f1_score(truth, predicted, labels=sorted(set(classes) | set(truth)),
                                        average="macro", zero_division=0)}
    write_json(directory / (prefix + ".json"), {"fitting_seconds": fit_seconds, "training_intervals": intervals, "device": verified,
               "cpu_seconds": process_time() - started_cpu, **performance})


def _layouts(budget, gpu_ids, worker_limit=16):
    # Independent fits scale across devices; every worker also gets a bounded host budget.
    for model in ("xgboost", "random_forest"):
        for n in (1, 2, 4, 8, 16):
            if n <= min(budget, worker_limit) and (n <= 4 or n * 8 <= budget):
                yield model, [None] * n, max(1, budget // n)
    if gpu_ids:
        yield "xgboost", gpu_ids[:1], budget
        if len(gpu_ids) > 1:
            yield "xgboost", gpu_ids, max(1, budget // len(gpu_ids))


def _profile(directory, index, model, slots, threads, trees, fits, gpu_map):
    import psutil
    from .apollo_hardware import gpu_inventory
    from .runtime import read_json
    workers = []
    stats = {"peak_worker_rss_mib": 0., "sampled_gpu_utilization_percent": {},
             "peak_device_used_mib": {}}
    started = monotonic()
    next_gpu_sample = started
    try:
        for worker, gpu in enumerate(slots):
            n = fits // len(slots) + int(worker < fits % len(slots))
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu_map[gpu]["uuid"] if gpu is not None else "",
                   **{name: str(threads) for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                       "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS")}}
            prefix = f"profile-{index}-{worker}"
            cmd = [sys.executable, "-m", "validation_studio.apollo_benchmark",
                   "--worker", str(directory), prefix, model, str(trees), str(threads),
                   "cpu" if gpu is None else "cuda:0", str(n)]
            with (directory / (prefix + ".log")).open("wb") as log:
                proc = subprocess.Popen(cmd, cwd=Path(__file__).resolve().parent.parent, env=env,
                                        stdout=log, stderr=subprocess.STDOUT)
            workers.append((proc, prefix))
        while any(proc.poll() is None for proc, _ in workers):
            rss = 0
            for proc, prefix in workers:
                if proc.poll() not in (0, None):
                    raise RuntimeError((directory / (prefix + ".log")).read_text(errors="replace")[-3500:])
                try:
                    rss += psutil.Process(proc.pid).memory_info().rss
                except psutil.NoSuchProcess:
                    pass
            stats["peak_worker_rss_mib"] = max(stats["peak_worker_rss_mib"], rss / 2**20)
            if slots[0] is not None:
                trigger = directory / f"profile-{index}.start"
                if not trigger.exists() and all((directory / (prefix + ".ready")).is_file() for _, prefix in workers):
                    trigger.touch()
            if slots[0] is not None and monotonic() >= next_gpu_sample:
                for card in gpu_inventory():
                    if card["index"] in slots:
                        key = str(card["index"])
                        for field, value in (("sampled_gpu_utilization_percent", card.get("utilization_percent")),
                                             ("peak_device_used_mib", card["total_mib"] - card["free_mib"])):
                            if value is not None:
                                stats[field][key] = max(stats[field].get(key, 0), value)
                next_gpu_sample = monotonic() + 1.
            sleep(.1)
        wall = monotonic() - started
        reports = []
        for proc, prefix in workers:
            if proc.wait() != 0:
                raise RuntimeError((directory / (prefix + ".log")).read_text(errors="replace")[-3500:])
            reports.append(read_json(directory / (prefix + ".json")))
    finally:
        for proc, _ in workers:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
    fitting = [x for report in reports for x in report["fitting_seconds"]]
    changes = sorted((t, step) for report in reports for begin, end in report["training_intervals"]
                     for t, step in ((begin, 1), (end, -1)))
    concurrent = maximum_concurrent = 0
    for _, change in changes:
        concurrent += change
        maximum_concurrent = max(maximum_concurrent, concurrent)
    return {"max_concurrent_fit_calls": maximum_concurrent, "model": model, "trees": trees, "gpu_ids": [x for x in slots if x is not None],
            "workers": len(slots), "threads_per_worker": threads, "fits": len(fitting),
            "wall_seconds": wall, "models_per_minute": len(fitting) * 60 / wall,
            "fit_seconds_mean": sum(fitting) / len(fitting),
            "cpu_seconds": sum(r["cpu_seconds"] for r in reports),
            "verified_devices": [r["device"] for r in reports],
            "accuracy": reports[0]["accuracy"], "macro_f1": reports[0]["macro_f1"], **stats}


def _recommended_threads(profiles):
    # Give each model/size equal weight, using measured end-to-end throughput.
    by_work = {}
    for run in profiles:
        if not run["gpu_ids"]:
            by_work.setdefault((run["model"], run["trees"]), {})[run["threads_per_worker"]] = run["models_per_minute"]
    normalized = {}
    for variants in by_work.values():
        best = max(variants.values())
        for threads, rate in variants.items():
            normalized.setdefault(threads, []).append(rate / best)
    return max(normalized, key=lambda threads: (geometric_mean(normalized[threads]), -threads))


def _parity(cpu, gpu):
    import numpy as np
    from sklearn.metrics import accuracy_score, f1_score
    with np.load(cpu, allow_pickle=False) as reference, np.load(gpu, allow_pickle=False) as candidate:
        truth = reference["truth"]
        if not np.array_equal(truth, candidate["truth"]) or not np.array_equal(reference["classes"], candidate["classes"]):
            raise ValueError("Held-out targets or class order differ.")
        if reference["probabilities"].shape != candidate["probabilities"].shape:
            raise ValueError("CPU and GPU prediction shapes differ.")
        delta = np.abs(reference["probabilities"] - candidate["probabilities"])
        left, right = reference["labels"], candidate["labels"]
        observed = sorted(set(reference["classes"]) | set(truth))
        f1_delta = f1_score(truth, right, labels=observed, average="macro", zero_division=0) - f1_score(
            truth, left, labels=observed, average="macro", zero_division=0)
        return {"accuracy_delta": float(accuracy_score(truth, right) - accuracy_score(truth, left)),
                "macro_f1_delta": float(f1_delta), "n_predictions": len(delta), "label_agreement": float(np.mean(reference["labels"] == candidate["labels"])),
                "mean_absolute_probability_delta": float(delta.mean()), "max_absolute_probability_delta": float(delta.max())}


def run_benchmark(data, output_dir, *, cpu_budget=None, gpus=None, trees=(32, 128),
                  repeats=2, max_windows=20000, measure_cv=False):
    """Benchmark matched model fits. Write outputs only into a new directory."""
    import numpy as np
    import sklearn
    import xgboost
    from .apollo_hardware import hardware_snapshot
    from .runtime import write_json

    machine = hardware_snapshot(output_dir)
    available = machine["cpu"]["logical"]
    budget = int(cpu_budget) if cpu_budget is not None else available
    if budget < 1 or budget > available or repeats < 1 or max_windows < 0:
        raise ValueError(f"Use a CPU budget from 1 to {available}, positive repeats and nonnegative max_windows.")
    trees = tuple(dict.fromkeys(int(n) for n in trees))
    if not trees or min(trees) <= 0:
        raise ValueError("Supply positive tree counts.")
    cards = machine["gpus"]
    gpu_map = {g["index"]: g for g in cards}
    if isinstance(gpus, str):
        gpus = [int(v) for v in gpus.split(",") if v.strip()]
    gpu_ids = list(gpu_map) if gpus is None else list(gpus)
    if len(set(gpu_ids)) != len(gpu_ids) or set(gpu_ids) - set(gpu_map) or len(gpu_ids) > budget:
        raise ValueError("GPU indices must be distinct, present and within the CPU worker budget.")
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=False)
    result = {"complete": False, "hardware_gpus": cards, "hardware": machine, "cpu_budget": budget, "profiles": [],
              "cpu_gpu_comparisons": [], "versions": {"xgboost": xgboost.__version__, "sklearn": sklearn.__version__,
                                                     "numpy": np.__version__}}
    try:
        with tempfile.TemporaryDirectory(dir=out, prefix="matrices-") as temp:
            directory = Path(temp)
            result["data"] = _prepare(Path(data).resolve(), directory, budget, max_windows)
            # Reserve half of current available RAM for the OS, scheduler and file cache.
            # An estimator may materialize several copies of the training matrix.
            matrix_bytes = (directory / "train_x.npy").stat().st_size
            worker_limit = max(1, machine["memory"]["available_bytes"] // (2 * (450 * 2**20 + 6 * matrix_bytes)))
            if len(gpu_ids) > worker_limit:
                raise ValueError("Insufficient host memory for all selected GPU processes. Reduce --max-windows or --gpus.")
            layouts = list(_layouts(budget, gpu_ids, worker_limit))
            fits = max(repeats, max(len(slots) for _, slots, _ in layouts))
            write_json(out / "benchmark.json", result)
            for size in trees:
                baseline = None
                for model, slots, threads in layouts:
                    i = len(result["profiles"])
                    profile = _profile(directory, i, model, slots, threads, size, fits, gpu_map)
                    sample = directory / f"profile-{i}-0.npz"
                    if model == "xgboost" and baseline is None:
                        baseline = sample
                    if slots[0] is not None:
                        for worker, gpu_id in enumerate(slots):
                            compared = _parity(baseline, directory / f"profile-{i}-{worker}.npz")
                            result["cpu_gpu_comparisons"].append({"trees": size, "gpu_ids": slots,
                                "compared_gpu": gpu_id, **compared})
                    result["profiles"].append(profile)
                    write_json(out / "benchmark.json", result)
        if measure_cv:
            from scripts.magnetometer_trial import revision_config
            from .engine import run_validation
            cfg = revision_config(budget)
            cfg["deployment"]["fit_final"] = False
            execution = {"preset": "loao", "device": "cpu"}
            folder = out / "fixed-loao"
            checkpoint = monotonic()
            run_validation(data, cfg, folder, execution=execution)
            end = monotonic()
            resumed = run_validation(data, cfg, folder, resume=True, execution=execution)
            result["cpu_fixed_loao"] = {"end_to_end_seconds": end - checkpoint, "resume_seconds": monotonic() - end,
                                        "reused_folds": resumed["resume"]["reused_folds"]}
        result["recommended_threads_per_job"] = _recommended_threads(result["profiles"])
        result["complete"] = True
        columns = ["model", "trees", "workers", "threads_per_worker", "gpu_ids", "fits", "wall_seconds",
                   "models_per_minute", "fit_seconds_mean", "cpu_seconds", "peak_worker_rss_mib", "accuracy", "macro_f1"]
        with (out / "throughput.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(result["profiles"])
    except Exception as error:
        result["error"] = str(error)
        raise
    finally:
        write_json(out / "benchmark.json", result)
    return result


if __name__ == "__main__" and len(sys.argv) == 9 and sys.argv[1] == "--worker":
    directory, prefix, model, trees, threads, device, fits = sys.argv[2:]
    _worker(Path(directory), prefix, model, int(trees), int(threads), device, int(fits))
