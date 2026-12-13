import numpy as np
import pytest

from validation_studio import apollo_benchmark as bench
from validation_studio.apollo_hardware import hardware_snapshot
from validation_studio.engine import default_config
from validation_studio.runtime import read_json, write_json


def tiny_matrices(data, directory, budget, limit):
    rng = np.random.default_rng(42)
    for split, n in (("train", 150), ("test", 72)):
        cls = np.arange(n) % 3
        x = rng.normal(0., .05, size=(n, 2)) + cls[:, None]
        y = np.asarray(["aa", "bb", "cc"])[cls]
        np.save(directory / f"{split}_x.npy", x)
        np.save(directory / f"{split}_y.npy", y)
    write_json(directory / "settings.json", {"config": default_config(), "columns": ["x", "y"],
               "classes": ["aa", "bb", "cc"]})
    return {"source_rows": 222, "feature_count": 2}


def test_matched_cpu_fits_are_verified_and_preserve_existing_results(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "_prepare", tiny_matrices)
    out = tmp_path / "benchmark"
    result = bench.run_benchmark("unused.csv", out, cpu_budget=1, gpus=[], trees=[4], repeats=1)
    assert result == read_json(out / "benchmark.json")
    assert result["complete"] and result["cpu_gpu_comparisons"] == []
    assert result["recommended_threads_per_job"] == 1
    assert all(p["verified_devices"][0]["actual_device"] == "cpu" for p in result["profiles"])
    assert all(p["accuracy"] > .9 and p["fits"] == 1 for p in result["profiles"])
    assert (out / "throughput.csv").is_file()
    with pytest.raises(FileExistsError):
        bench.run_benchmark("unused.csv", out, cpu_budget=1, gpus=[], trees=[4], repeats=1)


def test_benchmark_profiles_use_equal_work_and_distinct_devices():
    layouts = list(bench._layouts(8, [3, 0, 1, 2]))
    assert (len(layouts[-1][1]), len(set(layouts[-1][1]))) == (4, 4)
    for _, slots, threads in layouts:
        assert len(slots) * threads <= 8
    profiles = [{"model": model, "trees": trees, "gpu_ids": [], "threads_per_worker": threads,
                 "models_per_minute": rate}
                for model, trees in [("xgboost", 4), ("random_forest", 100)]
                for threads, rate in [(1, 50), (2, 40)]]
    assert bench._recommended_threads(profiles) == 1


def test_parity_compares_class_order_and_matched_probabilities(tmp_path):
    common = {"truth": ["aa", "bb", "aa"], "classes": ["aa", "bb"]}
    cpu = tmp_path / "cpu.npz"
    gpu = tmp_path / "gpu.npz"
    np.savez(cpu, **common, labels=["aa", "bb", "aa"], probabilities=[[.8, .2], [.2, .8], [.9, .1]])
    np.savez(gpu, **common, labels=["aa", "bb", "bb"], probabilities=[[.8, .2], [.3, .7], [.48, .52]])
    compared = bench._parity(cpu, gpu)
    assert compared["n_predictions"] == 3
    assert compared["label_agreement"] == pytest.approx(2 / 3)
    assert compared["accuracy_delta"] == pytest.approx(-1 / 3)
    assert compared["max_absolute_probability_delta"] == pytest.approx(.42)
    np.savez(gpu, truth=common["truth"], classes=["bb", "aa"])
    with pytest.raises(ValueError, match="class order"):
        bench._parity(cpu, gpu)


def test_real_cpu_gpu_fits_on_identical_windows_if_available(tmp_path, monkeypatch):
    machine = hardware_snapshot(tmp_path)
    if not machine["gpus"] or not machine["xgboost_build"].get("USE_CUDA"):
        pytest.skip("Requires a visible NVIDIA device and a CUDA-enabled XGBoost build")
    monkeypatch.setattr(bench, "_prepare", tiny_matrices)
    result = bench.run_benchmark("unused.csv", tmp_path / "matched", cpu_budget=1,
                                 gpus=[machine["gpus"][0]["index"]], trees=[12], repeats=1)
    matched, = result["cpu_gpu_comparisons"]
    assert matched["n_predictions"] == 72 and matched["label_agreement"] >= .90
    assert 0 <= matched["mean_absolute_probability_delta"] < .15
    assert result["profiles"][-1]["verified_devices"][0]["actual_device"] == "cuda:0"
