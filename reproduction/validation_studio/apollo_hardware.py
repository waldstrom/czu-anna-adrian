"""Inspect the resources actually visible to an Apollo worker and verify XGBoost training."""
from __future__ import annotations

import csv
import ctypes
from functools import lru_cache
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import uuid


_SMI_FIELDS = ("index", "uuid", "pci.bus_id", "name", "driver_version", "compute_cap",
               "memory.total", "memory.free", "utilization.gpu")
_PACKAGES = ("xgboost", "xgboost-cpu", "numpy", "pandas", "pyarrow", "scipy",
             "scikit-learn", "optuna", "joblib", "psutil", "matplotlib", "openpyxl")


def _run(args):
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=8, check=True)
    except (OSError, subprocess.SubprocessError) as exc:
        detail = (getattr(exc, "stderr", None) or str(exc)).strip()
        raise RuntimeError(f"{args[0]}: {detail}") from exc
    return result.stdout


@lru_cache(maxsize=8)
def _driver_visible_uuids(mask, device_order):
    """Resolve ordinal masks with CUDA's actual device order, which can differ from NVML's."""
    try:
        lib = ctypes.CDLL("libcuda.so.1")
        def check(code):
            if code:
                raise RuntimeError(f"CUDA driver API returned status {code} resolving visible GPU IDs")
        check(lib.cuInit(0))
        count = ctypes.c_int()
        check(lib.cuDeviceGetCount(ctypes.byref(count)))
        device_uuid = getattr(lib, "cuDeviceGetUuid_v2", None) or lib.cuDeviceGetUuid
        found = []
        for ordinal in range(count.value):
            device = ctypes.c_int()
            raw = (ctypes.c_ubyte * 16)()
            check(lib.cuDeviceGet(ctypes.byref(device), ordinal))
            check(device_uuid(ctypes.byref(raw), device.value))
            found.append("GPU-" + str(uuid.UUID(bytes=bytes(raw))))
        return tuple(found)
    except (OSError, AttributeError) as exc:
        raise RuntimeError("Cannot resolve CUDA_VISIBLE_DEVICES through the installed NVIDIA driver") from exc


def _apply_visibility(rows, mask):
    if mask is None:
        return rows
    if mask.strip() in {"", "-1"}:
        return []
    # Do not expand the SSH/Slurm allocation to GPUs visible only to nvidia-smi.
    # Resolving ordinals through the driver also honors CUDA_DEVICE_ORDER.
    visible = _driver_visible_uuids(mask, os.environ.get("CUDA_DEVICE_ORDER"))
    by_uuid = {row["uuid"].lower(): row for row in rows}
    try:
        return [by_uuid[value.lower()] for value in visible]
    except KeyError as exc:
        raise RuntimeError(f"CUDA reported a device absent from the physical NVIDIA inventory: {exc}") from exc


def gpu_inventory():
    """Query current physical IDs and memory in MiB. Unavailable telemetry raises."""
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is not None and mask.strip() in {"", "-1"}:
        return []
    output = _run(["nvidia-smi", "--query-gpu=" + ",".join(_SMI_FIELDS), "--format=csv,noheader,nounits"])
    rows = []
    for fields in csv.reader(output.splitlines(), skipinitialspace=True):
        if not fields:
            continue
        if len(fields) != len(_SMI_FIELDS):
            raise RuntimeError(f"Incomplete nvidia-smi response: {fields}")
        index, gpu_uuid, bus, name, driver, capability, total, free, use = [f.strip() for f in fields]
        try:
            row = {"index": int(index), "uuid": gpu_uuid, "pci_bus_id": bus, "name": name, "driver": driver,
                   "compute_capability": capability, "total_mib": int(total), "free_mib": int(free),
                   "utilization_percent": int(use) if use.isdigit() else None}
            if not gpu_uuid.startswith("GPU-") or row["total_mib"] <= 0 or not 0 <= row["free_mib"] <= row["total_mib"]:
                raise ValueError("invalid device ID or memory")
        except ValueError as exc:
            raise RuntimeError(f"Invalid nvidia-smi telemetry for GPU {index}: {fields}") from exc
        rows.append(row)
    return _apply_visibility(rows, mask)


def _cgroup_limits(root=Path("/sys/fs/cgroup"), membership=Path("/proc/self/cgroup")):
    """Effective cgroup-v2 limits, including quotas inherited from ancestors."""
    cpu_limits, mem_caps, mem_headroom = [], [], []
    try:
        suffix = next(line[3:] for line in membership.read_text().splitlines() if line.startswith("0::"))
    except (OSError, StopIteration):
        return None, None, None
    leaf = root.joinpath(*[p for p in Path(suffix).parts if p not in ("/", ".", "..")])
    directory = leaf
    while directory.is_relative_to(root):
        try:
            quota, period = (directory / "cpu.max").read_text().split()
            if quota != "max" and int(period) > 0:
                cpu_limits.append(max(1, int(quota) // int(period)))
        except (OSError, ValueError):
            pass
        try:
            limit = int((directory / "memory.max").read_text())
            used = int((directory / "memory.current").read_text())
            mem_caps.append(limit)
            mem_headroom.append(max(0, limit - used))
        except (OSError, ValueError):
            pass
        directory = directory.parent
    return min(cpu_limits, default=None), min(mem_caps, default=None), min(mem_headroom, default=None)


def _cpu_topology(affinity):
    """Count distinct socket/core pairs within the available CPU set."""
    try:
        output = _run(["lscpu", "-p=CPU,SOCKET,CORE,NODE"])
        records = [r for r in csv.reader(output.splitlines()) if r and not r[0].startswith("#") and int(r[0]) in affinity]
        if len(records) == len(affinity) and all(r[1].isdigit() and r[2].isdigit() for r in records):
            return {"physical": len({(r[1], r[2]) for r in records}),
                    "sockets": len({r[1] for r in records}), "numa_nodes": sorted({int(r[3]) for r in records if r[3].isdigit()}),
                    "source": "lscpu"}
    except (RuntimeError, IndexError, ValueError):
        pass
    try:
        records = [dict(line.split(":", 1) for line in record.splitlines() if ":" in line)
                   for record in Path("/proc/cpuinfo").read_text().strip().split("\n\n")]
        cores = set()
        seen = set()
        for record in records:
            info = {k.strip(): v.strip() for k, v in record.items()}
            if "processor" in info and int(info["processor"]) in affinity:
                seen.add(int(info["processor"]))
                cores.add((int(info["physical id"]), int(info["core id"])))
        if seen == set(affinity) and cores:
            return {"physical": len(cores), "sockets": len({s for s, _ in cores}), "numa_nodes": None, "source": "/proc/cpuinfo"}
    except (KeyError, OSError, ValueError):
        pass
    return {"physical": None, "sockets": None, "numa_nodes": None, "source": "unavailable"}


def _memory(memory_cap, memory_headroom):
    try:
        import psutil
        vm = psutil.virtual_memory()
        total, available = vm.total, vm.available
    except ImportError:
        # `doctor` can inspect a fresh Linux login before the Apollo venv exists.
        fields = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
        total = int(fields["MemTotal"].split()[0]) * 1024
        available = int(fields["MemAvailable"].split()[0]) * 1024
    if memory_cap is not None:
        total = min(total, memory_cap)
    if memory_headroom is not None:
        available = min(available, memory_headroom)
    return total, available


def available_memory_bytes():
    """Current host and cgroup headroom, without GPU probes or package imports."""
    _, cap, headroom = _cgroup_limits()
    return _memory(cap, headroom)[1]


def hardware_snapshot(path="."):
    """JSON-safe inventory; the scheduler must requery free memory before assigning work."""
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else list(range(os.cpu_count() or 1))
    quota, memory_cap, memory_headroom = _cgroup_limits()
    try:
        from joblib import cpu_count
        visible_cpus = cpu_count()
    except ImportError:
        visible_cpus = len(affinity)
    logical = min(len(affinity), visible_cpus, quota or len(affinity))
    total, available = _memory(memory_cap, memory_headroom)
    path = Path(path).resolve()
    while not path.exists():
        path = path.parent
    disk = shutil.disk_usage(path)
    packages = {}
    for name in _PACKAGES:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    try:
        import xgboost
        build = xgboost.build_info()
    except (OSError, ImportError, AttributeError, ValueError) as exc:
        build = {"error": str(exc)}
    try:
        gpus, gpu_error = gpu_inventory(), None
    except RuntimeError as exc:
        gpus, gpu_error = [], str(exc)
    return {"hostname": platform.node(), "platform": platform.platform(), "python": sys.version.split()[0],
            "python_executable": sys.executable, "packages": packages, "xgboost_build": build,
            "cpu": {"logical": logical, "host_logical": os.cpu_count(), "affinity": affinity,
                    "quota_cpus": quota, **_cpu_topology(affinity)},
            "memory": {"total_bytes": total, "available_bytes": available},
            "disk": {"path": str(path), "total_bytes": disk.total, "free_bytes": disk.free},
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "gpus": gpus, "gpu_error": gpu_error}


def verify_xgboost_device(model, expected_device):
    """Inspect a fitted Booster. Reject a CUDA request silently executed by the CPU updater."""
    booster = model.get_booster() if hasattr(model, "get_booster") else model
    config = json.loads(booster.save_config())["learner"]
    actual = config["generic_param"]["device"]
    gradient = config["gradient_booster"]
    updaters = [entry["name"] for entry in gradient.get("updater", [])]
    tree_method = gradient["gbtree_train_param"]["tree_method"]
    expected = "cuda:0" if expected_device == "cuda" else expected_device
    rounds = int(booster.num_boosted_rounds())
    if not rounds or actual != expected or (expected.startswith("cuda")
            and (tree_method != "hist" or "grow_gpu_hist" not in updaters)):
        raise RuntimeError(f"XGBoost training verification failed: requested {expected}, observed {actual}, "
                           f"tree method {tree_method}, updaters {updaters}, rounds {rounds}")
    return {"requested_device": expected, "actual_device": actual, "tree_method": tree_method,
            "updater": ",".join(updaters), "boosted_rounds": rounds}


def _probe_child():
    import numpy as np
    import xgboost as xgb

    build = xgb.build_info()
    if not build.get("USE_CUDA"):
        raise RuntimeError(f"XGBoost {xgb.__version__} was built without GPU support; run ./apollo.sh setup")
    version = build.get("CUDA_VERSION") or []
    if not version or int(version[0]) != 12:
        raise RuntimeError(f"Apollo V100 environment requires a CUDA 12 XGBoost binary; found {version}")
    assigned = os.environ["CUDA_VISIBLE_DEVICES"]
    visible = _driver_visible_uuids(assigned, os.environ.get("CUDA_DEVICE_ORDER"))
    if list(visible) != [assigned]:
        raise RuntimeError(f"Physical device assignment mismatch: requested {assigned}, saw {visible}")
    rng = np.random.default_rng(42)
    features = rng.normal(size=(4096, 12)).astype("float32")
    data = xgb.DMatrix(features, label=(features[:, 0] > 0).astype("int8"), nthread=1)
    start = time.monotonic()
    fitted = xgb.train({"device": "cuda:0", "tree_method": "hist", "objective": "binary:logistic",
                        "seed": 42, "nthread": 1, "max_depth": 3}, data, num_boost_round=8)
    evidence = verify_xgboost_device(fitted, "cuda:0")
    predictions = fitted.predict(data)
    if not np.isfinite(predictions).all():
        raise RuntimeError("GPU probe produced non-finite predictions")
    return {**evidence, "gpu_uuid": assigned, "xgboost": xgb.__version__, "cuda_version": version,
            "rows": len(features), "elapsed_seconds": time.monotonic() - start}


def probe_device(gpu, timeout=90):
    """Run a real fit in a clean interpreter that can see precisely one physical device."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu["uuid"], OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1")
    proc = subprocess.run([sys.executable, "-m", "validation_studio.apollo_hardware", "--probe-child"],
                          env=env, capture_output=True, text=True, timeout=timeout)
    if proc.returncode:
        raise RuntimeError(f"GPU {gpu['index']} ({gpu['uuid']}) probe failed: {proc.stderr.strip()[-1500:]}")
    return json.loads(proc.stdout)


def doctor(path=".", *, probe=False):
    report = hardware_snapshot(path)
    report["probes"] = []
    errors = []
    if report["gpu_error"]:
        errors.append(report["gpu_error"])
    elif not report["gpus"]:
        errors.append("No physical NVIDIA GPUs are visible to the current allocation.")
    if not report["xgboost_build"].get("USE_CUDA"):
        errors.append("A GPU-enabled XGBoost build is required for CUDA jobs.")
    if probe and not errors:
        for gpu in report["gpus"]:
            try:
                report["probes"].append(probe_device(gpu))
            except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
                errors.append(str(exc))
    report["gpu_ready"] = bool(probe and report["probes"] and not errors)
    report["errors"] = errors
    return report


if __name__ == "__main__":
    if sys.argv[1:] != ["--probe-child"]:
        raise SystemExit("Run ./apollo.sh doctor for the hardware report")
    try:
        print(json.dumps(_probe_child()))
    except (RuntimeError, ValueError, OSError) as error:
        print(error, file=sys.stderr)
        raise SystemExit(1)
