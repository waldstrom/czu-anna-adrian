"""Opt-in performance tests for Deer Studio, separate from the quick CUDA check.

All inputs are bundled assets. The worker uses an isolated scratch directory
and never publishes a recording, result, fitted model or queue entry.
"""
from __future__ import annotations

from pathlib import Path
import os
from statistics import median
import subprocess
import sys
import tempfile
import threading
from time import perf_counter, sleep

from fastapi import HTTPException
from joblib import cpu_count

from .runtime import read_json, write_json

MODEL = "motion-6"
SOURCE = "032_DT1_3.txt"
FIT_ROWS = 82_307  # Size of a study screening split.
ROUNDS = 200
DEPTH = 5
TIMEOUT = 300


def new_report():
    stages = [
        ("prepare", "Data preparation", "DDMT parsing, VeDBA, time index, Parquet and compressed CSV."),
        ("features", "Feature extraction", "One-second windows with motion and temporal context."),
        ("inference", "Model inference", "Median of three warm Motion passes including imputation and matrix transfer."),
        ("pipeline", "Apply model", "From the prepared table through features, predictions, activity index and CSVs."),
        ("fit", "Model training", f"One multiclass XGBoost fit with median imputation, depth {DEPTH}, no validation."),
    ]
    tests = [dict(id=key, name=name, device=device, status="pending", detail=detail,
                  ms=None, count=None, unit="samples" if key == "prepare" else "windows",
                  per_second=None, realtime=None)
             for device in ("cpu", "cuda") for key, name, detail in stages
             if device == "cpu" or key in ("inference", "fit")]
    workload = dict(source=SOURCE, model=MODEL, samples=None, windows=None, features=None,
                    classes=None, model_rounds=None, fit_windows=FIT_ROWS, rounds=ROUNDS,
                    depth=DEPTH, threads=min(8, cpu_count()), seed=42, learning_rate=.1,
                    fit_data="Large inference and training reuse DT1 feature rows sampled "
                             "with replacement. Training labels are drawn from Motion model probabilities.")
    return dict(status="running", stage="Detecting hardware", elapsed_s=0., error=None,
                hardware=None, workload=workload, tests=tests)


def _finish(report, status, message=None):
    for test in report["tests"]:
        if test["status"] == "running":
            test.update(status=status, detail=message or "Stopped.")
        elif test["status"] == "pending":
            test.update(status="skipped", detail="Not run.")
    report.update(status=status, stage=status.capitalize(), error=message)


def run_suite(report, update, workdir):
    """Exercise the same reader, feature, XGBoost and export paths as field jobs."""
    import numpy as np
    import pandas as pd
    import xgboost as xgb
    from . import field_engine as engine
    from .field_api import prepare, _study_recording

    started = perf_counter()
    workload = report["workload"]
    workload["xgboost_version"] = xgb.__version__

    def send():
        report["elapsed_s"] = round(perf_counter() - started, 2)
        update(report)

    def measure(key, work, count, *, device="cpu", repeats=1, warmup=None):
        row = next(x for x in report["tests"] if x["id"] == key and x["device"] == device)
        row["status"] = "running"
        report["stage"] = device.upper() + " · " + row["name"]
        send()
        if warmup:
            warmup()
        durations = []
        for _ in range(repeats):
            start = perf_counter()
            result = work()
            durations.append(perf_counter() - start)
        elapsed = median(durations)
        n = count(result) if callable(count) else count
        speed = round(n / elapsed, 2)
        row.update(status="completed", count=n, ms=round(1000 * elapsed, 2), per_second=speed,
                   trials_ms=[round(1000 * t, 2) for t in durations],
                   realtime=speed if key not in ("prepare", "fit") else None)
        if key == "fit":
            report["hardware"]["benchmark_ms"][device] = row["ms"]
        send()
        return result

    def prepare_input():
        source, expected = _study_recording(Path(SOURCE).stem, scratch=workdir)
        workload.update(source_sha256=expected, source_normalized=source.parent == workdir)
        info = prepare(source, SOURCE, workdir, None, True, 0, None, False)
        if info["sha256"] != expected:
            raise ValueError(f"{SOURCE} changed during preparation. Restore the recording and retry.")
        return info

    def pipeline():
        output = engine.run_field(pd.read_parquet(table), workdir / "outputs",
                                  model_dir=MODEL, device="cpu", job=workdir, log=lambda _: None)
        if output["windows"] != workload["windows"] or not output.get("activity"):
            raise ValueError("Inconsistent Apply model result.")
        return output["windows"]

    def run_device(params, labels=None):
        # _predict and _fit both verify XGBoost's actual device. Never count
        # automatic CPU fallback as a CUDA timing.
        device = params["device"]
        proba = measure("inference", lambda: engine._predict(base, X, classes, params), len(X),
                        device=device, repeats=3, warmup=lambda: engine._predict(base, X.iloc[:1024], classes, params))
        # Both devices receive identical features and synthetic labels.
        if device == "cpu":
            measure("pipeline", pipeline, int)
            draw = rng.random(len(X))[:, None]
            codes = (draw > proba.cumsum(axis=1)[:, :-1]).sum(axis=1)
            # Tiny fixture workloads can miss rare classes.
            if len(np.unique(codes)) < len(classes):
                codes[:len(classes)] = np.arange(len(classes))
            labels = np.take(classes, codes)

        def fit():
            model = engine._fit(X, labels, params)
            if len(model["classes"]) != len(classes) or model["booster"].num_boosted_rounds() != ROUNDS:
                raise ValueError("Incomplete XGBoost benchmark fit.")

        measure("fit", fit, len(X), device=device)
        return labels

    try:
        hardware = report["hardware"] = engine.hardware()
        gpu = hardware.get("profile") != "cpu" and (hardware.get("gpus") or hardware.get("profile") == "cuda")
        if not gpu:
            hardware["cuda_ready"] = False
            for test in report["tests"]:
                if test["device"] == "cuda":
                    test.update(status="skipped", detail="CPU environment active." if hardware.get("profile") == "cpu"
                                else "No NVIDIA GPU detected.")
        info = measure("prepare", prepare_input, lambda result: result["source_rows"])
        workload["samples"] = info["source_rows"]
        report["stage"] = "Loading prepared data and the Motion model"
        send()
        table = workdir / "samples.parquet"
        frame = pd.read_parquet(table)
        base = engine._load(MODEL)
        classes = base["classes"]
        cfg = engine._config(base, True, 1)
        workload.update(classes=len(classes), model_rounds=base["booster"].num_boosted_rounds())
        batch = measure("features", lambda: engine.extract_features(engine._rows(frame, cfg, True), cfg),
                        lambda b: len(b.X))
        workload.update(windows=len(batch.X), features=batch.X.shape[1])
        report["stage"] = "Building the large benchmark matrix"
        send()
        params = dict(device="cpu", nthread=workload["threads"], rounds=ROUNDS, max_depth=DEPTH,
                      seed=workload["seed"], tree_method="hist", learning_rate=workload["learning_rate"])
        engine._training_limit(FIT_ROWS, batch.X.shape[1], len(classes), params, workdir)
        rng = np.random.default_rng(workload["seed"])
        X = batch.X.iloc[rng.integers(len(batch.X), size=FIT_ROWS)].reset_index(drop=True)
        cpu_labels = run_device(params)
        if gpu:
            try:
                run_device(dict(params, device="cuda"), cpu_labels)
            except Exception as exc:
                reason = f"CUDA test failed. {str(exc)[:350]}"
                hardware["cuda_ready"] = False
                hardware["detail"] = reason + " " + engine._CUDA_HELP
                for test in report["tests"]:
                    if test["status"] == "running":
                        test.update(status="failed", detail=reason)
            else:
                hardware.update(cuda_ready=True, detail="CUDA fit and predictions verified on visible device 0.")
        _finish(report, "completed")
    except Exception as exc:
        message = str(getattr(exc, "detail", exc))[:500] or type(exc).__name__
        _finish(report, "failed", report["stage"] + " · " + message)
    send()
    return report


class Benchmark:
    """One isolated worker per desktop. The watchdog owns cleanup even without a browser."""

    def __init__(self, desktop):
        self.desktop = desktop
        self.process = None
        self.result = {**new_report(), "status": "idle", "stage": ""}

    @property
    def running(self):
        return self.process is not None

    def require_idle(self):
        if self.running:
            raise HTTPException(409, "Stop the hardware benchmark or wait for it to finish.")

    def get(self):
        with self.desktop.lock:
            if not self.running:
                return self.result
            # Windows can deny a read during the worker's atomic replacement.
            # Serve the last snapshot without delaying the next poll or stop.
            try:
                self.result = read_json(self.path / "progress.json") or self.result
            except PermissionError:
                pass
            return {**self.result, "status": "running", "elapsed_s": self.elapsed()}

    def _final_report(self):
        # No more polls after cleanup. Retry briefly, then let the watchdog
        # report persistent errors rather than declaring a stale result final.
        path = self.path / "progress.json"
        for delay in (.025, .05, .1):
            try:
                return read_json(path)
            except PermissionError:
                sleep(delay)
        return read_json(path)

    def elapsed(self):
        return round(perf_counter() - self.started, 2)

    def start(self):
        with self.desktop.lock:
            self.require_idle()
            self.desktop.queue.require_owner()
            if self.desktop.check() or not self.desktop.importing.acquire(blocking=False):
                raise HTTPException(409, "Wait for the active field analysis or import to finish.")
            self.result = new_report()
            self.started = perf_counter()
            self.cancelled = False
            try:
                self.scratch = tempfile.TemporaryDirectory(prefix="benchmark-", dir=self.desktop.jobs.parent)
                self.path = Path(self.scratch.name)
                with (self.path / "worker.log").open("wb") as log:
                    # Do not spin on OpenMP barriers on a shared workstation.
                    env = dict(os.environ, PYTHONIOENCODING="utf-8", OPENBLAS_NUM_THREADS="1",
                               MKL_NUM_THREADS="1", OMP_NUM_THREADS=str(self.result["workload"]["threads"]))
                    env.setdefault("OMP_WAIT_POLICY", "PASSIVE")
                    self.process = subprocess.Popen(
                        [sys.executable, "-m", "deer_studio.field_benchmark", str(self.path.resolve())],
                        cwd=Path(__file__).resolve().parents[1], stdout=log, stderr=subprocess.STDOUT, env=env)
                self.monitor = threading.Thread(target=self._watch, name="hardware-benchmark", daemon=True)
                self.monitor.start()
            except (OSError, RuntimeError) as exc:
                if self.process:
                    self.process.kill()
                    self.process.wait()
                self._release()
                _finish(self.result, "failed", str(exc))
                raise HTTPException(500, f"Could not start the benchmark. {exc}") from exc
            return self.get()

    def _release(self):
        self.process = None
        self.desktop.importing.release()
        if getattr(self, "scratch", None):
            self.scratch.cleanup()

    def _watch(self):
        timeout = False
        try:
            self.process.wait(timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            timeout = True
            self.process.kill()
            self.process.wait()
        with self.desktop.lock:
            try:
                self.result = self._final_report() or self.result
                if self.cancelled:
                    _finish(self.result, "cancelled")
                elif timeout:
                    _finish(self.result, "failed", f"Benchmark exceeded {TIMEOUT} seconds.")
                elif self.process.returncode or self.result["status"] == "running":
                    detail = (self.path / "worker.log").read_text(encoding="utf-8", errors="replace")[-400:]
                    _finish(self.result, "failed", detail.strip() or "The benchmark process stopped unexpectedly.")
            except OSError as exc:
                _finish(self.result, "failed", f"Cannot read the benchmark results. {exc}")
            finally:
                self.result["elapsed_s"] = self.elapsed()
                self._release()

    def stop(self):
        with self.desktop.lock:
            if not self.running:
                return self.result
            self.cancelled = True
            self.process.kill()
            monitor = self.monitor
        monitor.join()
        return self.get()


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    run_suite(new_report(), lambda value: write_json(folder / "progress.json", value), folder)
