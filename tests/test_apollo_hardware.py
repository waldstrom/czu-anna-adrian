"""Apollo inventory, scheduler limits, isolation and actual learner-device evidence."""
import json
import pytest

from validation_studio import apollo_hardware as hw


def test_cgroup_limits_apply_to_ancestors_and_memory_headroom(tmp_path):
    root = tmp_path / "cgroup"
    leaf = root / "farm" / "user"
    leaf.mkdir(parents=True)
    (root / "cpu.max").write_text("max 100000")
    (leaf.parent / "cpu.max").write_text("350000 100000")
    (leaf / "memory.max").write_text("max")
    (root / "memory.max").write_text("4000000")
    (root / "memory.current").write_text("1000000")
    (leaf.parent / "memory.max").write_text("2500000")
    (leaf.parent / "memory.current").write_text("100000")
    member = tmp_path / "self-cgroup"
    member.write_text("0::/farm/user\n")
    assert hw._cgroup_limits(root, member) == (3, 2500000, 2400000)


_SMI = """2, GPU-bbbb, 00000000:41:00.0, Tesla V100, 535.1, 7.0, 32768, 28000, 10
5, GPU-aaaa, 00000000:81:00.0, Tesla V100, 535.1, 7.0, 32768, 31000, 0"""


def test_gpu_inventory_honors_driver_device_ordinals(monkeypatch):
    monkeypatch.setattr(hw, "_run", lambda args: _SMI)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(hw, "_driver_visible_uuids", lambda mask, order: ("GPU-aaaa",))
    rows = hw.gpu_inventory()
    assert [(r["index"], r["uuid"], r["free_mib"]) for r in rows] == [(5, "GPU-aaaa", 31000)]
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    assert [r["index"] for r in hw.gpu_inventory()] == [2, 5]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert hw.gpu_inventory() == []


def test_gpu_inventory_requires_actual_device_memory(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(hw, "_run", lambda args: _SMI.replace("28000", "[N/A]"))
    with pytest.raises(RuntimeError, match="telemetry"):
        hw.gpu_inventory()


def test_actual_cpu_fit_cannot_count_as_cuda_evidence():
    import numpy as np
    import xgboost as xgb
    data = xgb.DMatrix(np.arange(64).reshape(32, 2), label=np.arange(32) % 2, nthread=1)
    model = xgb.train({"tree_method": "hist", "device": "cpu", "nthread": 1}, data, num_boost_round=2)
    evidence = hw.verify_xgboost_device(model, "cpu")
    assert evidence["actual_device"] == "cpu" and evidence["boosted_rounds"] == 2
    with pytest.raises(RuntimeError, match="requested cuda:0, observed cpu"):
        hw.verify_xgboost_device(model, "cuda:0")


def test_cuda_evidence_requires_matching_physical_isolation_and_gpu_updater():
    class Booster:
        def __init__(self, device, updater):
            self.device = device
            self.updater = updater

        def save_config(self):
            return json.dumps({"learner": {"generic_param": {"device": self.device},
                "gradient_booster": {"gbtree_train_param": {"tree_method": "hist"},
                                     "updater": [{"name": self.updater}]}}})

        def num_boosted_rounds(self):
            return 8

    for device, updater in [("cuda:1", "grow_gpu_hist"), ("cuda:0", "grow_quantile_histmaker")]:
        with pytest.raises(RuntimeError):
            hw.verify_xgboost_device(Booster(device, updater), "cuda:0")
    assert hw.verify_xgboost_device(Booster("cuda:0", "grow_gpu_hist"), "cuda:0")["updater"] == "grow_gpu_hist"


def test_doctor_gpu_probe_errors_block_ready_and_other_cards_still_tested(monkeypatch):
    snapshot = {"gpu_error": None, "gpus": [{"index": 3}, {"index": 5}], "xgboost_build": {"USE_CUDA": True}}
    monkeypatch.setattr(hw, "hardware_snapshot", lambda path: snapshot.copy())
    def check(row):
        if row["index"] == 3:
            raise RuntimeError("no kernel image for device 3")
        return {"device": 5}
    monkeypatch.setattr(hw, "probe_device", check)
    report = hw.doctor(probe=True)
    assert not report["gpu_ready"] and report["probes"] == [{"device": 5}]
    assert "no kernel image" in report["errors"][0]


def test_real_gpu_probe_when_available():
    snapshot = hw.hardware_snapshot()
    if not snapshot["gpus"] or not snapshot["xgboost_build"].get("USE_CUDA"):
        pytest.skip("GPU-enabled XGBoost and a visible NVIDIA GPU are required")
    result = hw.probe_device(snapshot["gpus"][0])
    assert result["actual_device"] == "cuda:0" and result["updater"] == "grow_gpu_hist"
