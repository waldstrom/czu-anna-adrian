"""Check installation profiles without changing the test runner's own environment."""
from pathlib import Path
import subprocess
import sys

import pytest

from scripts import studio_setup as setup


def test_cuda_installer_pins_full_xgboost_in_separate_requirements():
    cuda = (setup.ROOT / "requirements-studio-cuda.txt").read_text(encoding="utf-8")
    common = (setup.ROOT / "requirements-studio-common.txt").read_text(encoding="utf-8")
    assert "xgboost==3.0.5" in cuda.splitlines()
    assert "xgboost-cpu" not in cuda + common


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "ROOT", tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    for suffix in ("", "-common", "-cuda"):
        spec = "xgboost==3.0.5" if suffix == "-cuda" else suffix or "cpu"
        (tmp_path / f"requirements-studio{suffix}.txt").write_text(spec)
    return tmp_path


def test_stamp_requires_success_and_covers_shared_dependencies(project, monkeypatch):
    calls = []

    def command(args, **kwargs):
        calls.append(args)
        if args[1:3] == ["-m", "venv"]:
            folder = Path(args[3])
            python = folder / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
            python.parent.mkdir(parents=True)
            python.touch()
        if len(calls) == 3:
            raise subprocess.CalledProcessError(1, args)

    monkeypatch.setattr(setup.subprocess, "run", command)
    with pytest.raises(subprocess.CalledProcessError):
        setup.environment(False)
    assert not (project / ".validation-venv/requirements.sha256").exists()
    cpu = setup.environment(False)
    assert Path(cpu).is_relative_to(project / ".validation-venv")
    assert calls[-2][-1] == str(project / "requirements-studio.txt")
    cached = len(calls)
    assert setup.environment(False) == cpu
    assert len(calls) == cached
    (project / "requirements-studio-common.txt").write_text("changed")
    setup.environment(False)
    assert len(calls) == cached + 2
    assert not (project / ".studio-cuda").exists()
    assert Path(setup.environment(True)).is_relative_to(project / ".studio-cuda")
    assert calls[-2][-1] == str(project / "requirements-studio-cuda.txt")
    assert setup.environment(False) == cpu


def launch(monkeypatch, system="win32", arch="AMD64", options=(), *, inventory="RTX 3090, 610.88",
           outcomes=(), install_error=False):
    """Simulate both launcher processes, keeping production profile selection."""
    profiles, commands, probes = [], [], []
    responses = iter(outcomes)

    def environment(cuda):
        profiles.append(cuda)
        if cuda and install_error:
            raise subprocess.CalledProcessError(1, "pip install")
        return "CUDA python" if cuda else "CPU python"

    def run(args, **kwargs):
        probes.append(args)
        if args[0] == "nvidia-smi":
            assert kwargs["timeout"] <= 5
            if isinstance(inventory, Exception):
                raise inventory
            return subprocess.CompletedProcess(args, 0, inventory)
        if args[1:3] == ["-m", "pip"]:
            return subprocess.CompletedProcess(args, 0)
        assert args == ["CUDA python", "-m", "validation_studio.field_engine", "cuda"]
        result = next(responses, "20.12")
        if isinstance(result, Exception):
            raise result
        if isinstance(result, tuple):
            return subprocess.CompletedProcess(args, 1, "", result[0])
        return subprocess.CompletedProcess(args, 0, result, "")

    monkeypatch.setattr(setup.sys, "platform", system)
    monkeypatch.setattr(setup.platform, "machine", lambda: arch)
    monkeypatch.setattr(setup, "environment", environment)
    monkeypatch.setattr(setup.subprocess, "run", run)
    monkeypatch.setattr(setup.os, "execve", lambda exe, cmd, env: commands.append((cmd, env)))
    monkeypatch.setattr(setup.subprocess, "call", lambda cmd, env: commands.append((cmd, env)))
    server_args = ["--port", "8766", "--data-dir", "a local directory"]
    setup.main([*server_args, *options])
    (command, env), = commands
    profile = "cuda" if profiles[-1] else "cpu"
    assert env["DEER_STUDIO_PROFILE"] == profile
    assert command == [f"{profile.upper()} python", "-m", "validation_studio", "--open", *server_args]
    return profiles, probes, env["DEER_STUDIO_SETUP_DETAIL"]


@pytest.mark.parametrize("system,arch", [("win32", "AMD64"), ("linux", "x86_64")])
def test_double_click_prefers_verified_cuda_even_with_existing_cpu(project, monkeypatch, system, arch):
    (project / ".validation-venv").mkdir()
    calls, probes, detail = launch(monkeypatch, system, arch)
    assert calls == [True]
    assert [p[0] for p in probes] == ["nvidia-smi", "CUDA python"]
    assert "CUDA verified" in detail
    log = (project / ".validation_studio/setup.log").read_text(encoding="utf-8")
    assert "RTX 3090" in log and "610.88" in log and detail in log


@pytest.mark.parametrize("inventory", ["", FileNotFoundError(), subprocess.TimeoutExpired("nvidia-smi", 5)])
def test_driver_tool_unavailable_uses_cpu(project, monkeypatch, inventory):
    profiles, probes, detail = launch(monkeypatch, inventory=inventory)
    assert profiles == [False] and len(probes) == 1 and "CPU" in detail


@pytest.mark.parametrize("system,arch,options,expected", [
    ("win32", "AMD64", ["--cpu"], [False]),
    ("linux", "x86_64", ["--cpu"], [False]),
    ("linux", "x86_64", ["--cuda"], [True]),
    ("win32", "AMD64", ["--cuda"], [True]),
    ("darwin", "arm64", ["--cuda"], [False]),
    ("linux", "aarch64", [], [False]),
])
def test_explicit_profiles_and_unsupported_systems(project, monkeypatch, system, arch, options, expected):
    calls, probes, _ = launch(monkeypatch, system, arch, options)
    assert calls == expected
    assert not any(p[0] == "nvidia-smi" for p in probes)


def test_hidden_gpu_and_conflicting_options(project, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    assert launch(monkeypatch)[0:2] == ([False], [])
    with pytest.raises(SystemExit, match="either"):
        setup.main(["--cuda", "--cpu"])


@pytest.mark.parametrize("outcome", [("CUDA driver unavailable",), subprocess.TimeoutExpired("probe", 60),
                                      "nan", "invalid"])
def test_probe_failure_starts_cpu_and_records_reason(project, monkeypatch, outcome):
    profiles, _, detail = launch(monkeypatch, outcomes=[outcome])
    assert profiles == [True, False]
    assert "Using CPU" in detail
    assert detail in (project / ".validation_studio/setup.log").read_text(encoding="utf-8")


def test_cuda_install_failure_uses_separate_cpu_environment(project, monkeypatch):
    profiles, _, detail = launch(monkeypatch, install_error=True)
    assert profiles == [True, False] and "pip install" in detail


def test_hidden_gpu_warning_explains_visibility_instead_of_reinstalling(project, monkeypatch):
    warning = "No visible GPU is found, setting device to CPU.\nXGBoost is not compiled with CUDA support."
    profiles, probes, detail = launch(monkeypatch, outcomes=[(warning,)])
    assert profiles == [True, False] and "CUDA_VISIBLE_DEVICES" in detail
    assert "not compiled" not in detail and not any("--force-reinstall" in cmd for cmd in probes)


@pytest.mark.parametrize("repair_succeeds", [True, False])
def test_wrong_cuda_wheel_is_repaired_once_then_rechecked(project, monkeypatch, repair_succeeds):
    error = ("XGBoost 3.0.5 was built without CUDA.",)
    profiles, probes, _ = launch(monkeypatch, outcomes=[error, "3.2" if repair_succeeds else error])
    assert profiles == ([True] if repair_succeeds else [True, False])
    repairs = [cmd for cmd in probes if "--force-reinstall" in cmd]
    assert len(repairs) == 1 and repairs[0][0] == "CUDA python" and repairs[0][-1] == "xgboost==3.0.5"
    assert sum("validation_studio.field_engine" in cmd for cmd in probes) == 2


def test_missing_cuda_package_pin_falls_back_without_guessing_version(project, monkeypatch):
    (project / "requirements-studio-cuda.txt").write_text("xgboost")
    calls, probes, detail = launch(monkeypatch, outcomes=[("XGBoost was built without CUDA.",)])
    assert calls == [True, False] and "Missing XGBoost version" in detail
    assert not any("--force-reinstall" in cmd for cmd in probes)


def test_legacy_linux_avoids_cpu_only_manylinux_wheel(project, monkeypatch):
    monkeypatch.setattr(setup.platform, "libc_ver", lambda: ("glibc", "2.17"))
    calls, _, detail = launch(monkeypatch, "linux", "x86_64")
    assert calls == [False] and "glibc" in detail
