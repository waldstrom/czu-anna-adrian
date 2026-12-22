"""Check installation profiles without changing the test runner's own environment."""
from pathlib import Path
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from scripts import studio_setup as setup


@pytest.mark.skipif(sys.platform == "win32", reason="requires a POSIX shell")
@pytest.mark.parametrize("candidate", [True, False])
def test_shell_ignores_nonfunctional_python(tmp_path, candidate):
    launcher = tmp_path / "launch_deer_studio.sh"
    launcher.write_bytes((setup.ROOT / launcher.name).read_bytes())
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/studio_setup.py").write_bytes(Path(setup.__file__).read_bytes())
    env = {**os.environ, "PATH": str(tmp_path), "STUDIO_PYTHON": ""}
    for name in ("dirname", "python3.12", "python3"):
        tool = tmp_path / name
        tool.write_text("#!/bin/sh\n" + ("echo ." if name == "dirname" else "exit 0"))
        tool.chmod(0o755)
    if candidate:
        (tmp_path / "python3.11").symlink_to(sys.executable)
    result = subprocess.run(["/bin/bash", str(launcher), "--cpu", "--cuda"], cwd=tmp_path,
                            capture_output=True, text=True, env=env, timeout=20)
    assert result.returncode == 1
    if candidate:
        assert "Using CPython" in result.stdout and "Choose either" in result.stderr
    else:
        assert "Install 64-bit Python" in result.stderr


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
        if "--probe-venv" in args:
            return subprocess.CompletedProcess(args, 73, setup.runtime_tag(), "")
        calls.append(args)
        if args[1:3] == ["-m", "venv"]:
            folder = Path(args[3])
            python = folder / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
            python.parent.mkdir(parents=True)
            python.touch()
            (folder / "pyvenv.cfg").write_text("home = runtime\n")
        if len(calls) == 3:
            raise subprocess.CalledProcessError(1, args)

    monkeypatch.setattr(setup.subprocess, "run", command)
    with pytest.raises(subprocess.CalledProcessError):
        setup.environment(False)
    assert not (project / ".studio-cpu/requirements.sha256").exists()
    cpu = setup.environment(False)
    assert Path(cpu).is_relative_to(project / ".studio-cpu")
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
        assert args == ["CUDA python", "-m", "deer_studio.field_engine", "cuda"]
        result = next(responses, "20.12")
        if isinstance(result, Exception):
            raise result
        if isinstance(result, tuple):
            return subprocess.CompletedProcess(args, 1, "", result[0])
        return subprocess.CompletedProcess(args, 0, result, "")

    monkeypatch.setattr(setup.sys, "platform", system)
    monkeypatch.setattr(setup.sysconfig, "get_config_var", lambda name: 0)
    if system == "win32":
        monkeypatch.setattr(setup.sysconfig, "get_platform", lambda: "win-amd64")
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
    browser = [] if "--no-open" in options else ["--open"]
    assert command == [f"{profile.upper()} python", "-m", "deer_studio", *browser, *server_args]
    return profiles, probes, env["DEER_STUDIO_SETUP_DETAIL"]


@pytest.mark.parametrize("system,arch", [("win32", "AMD64"), ("linux", "x86_64")])
def test_double_click_prefers_verified_cuda_even_with_existing_cpu(project, monkeypatch, system, arch):
    (project / ".studio-cpu").mkdir()
    calls, probes, detail = launch(monkeypatch, system, arch)
    assert calls == [True]
    assert [p[0] for p in probes] == ["nvidia-smi", "CUDA python"]
    assert "CUDA verified" in detail
    log = (project / ".deer_studio/setup.log").read_text(encoding="utf-8")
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


def test_headless_launch_forwards_workspace_and_port(project, monkeypatch):
    assert launch(monkeypatch, options=["--cpu", "--no-open"])[0] == [False]
    with pytest.raises(SystemExit, match="either"):
        setup.main(["--open", "--no-open"])


@pytest.mark.parametrize("success", [True, False])
def test_setup_only_checks_cached_cpu_without_starting_server(project, monkeypatch, success):
    commands = []
    def run(args, **kwargs):
        commands.append(args)
        if not success and args[-1] == "cpu":
            raise subprocess.CalledProcessError(1, args)

    monkeypatch.setattr(setup, "environment", lambda cuda: "test-python")
    monkeypatch.setattr(setup.subprocess, "run", run)
    monkeypatch.setattr(setup.subprocess, "call", lambda *_a, **_k: pytest.fail("server started"))
    monkeypatch.setattr(setup.os, "execve", lambda *_a, **_k: pytest.fail("server started"))
    assert setup.main(["--cpu", "--setup-only"]) == (0 if success else 1)
    imports, fit = commands
    assert "deer_studio.server" in imports[-1]
    assert fit == ["test-python", "-m", "deer_studio.field_engine", "cpu"]
    log = (project / ".deer_studio/setup.log").read_text()
    assert ("ready for CPU training" in log) == success


def test_setup_log_respects_existing_workspace(project):
    previous = project / ".validation_studio"
    (previous / "field").mkdir(parents=True)
    setup.log("prior workspace")
    assert "prior workspace" in (previous / "setup.log").read_text()
    current = project / ".deer_studio"
    assert not current.exists()
    (current / "field").mkdir(parents=True)
    setup.log("current workspace")
    assert "current workspace" in (current / "setup.log").read_text()
    assert "current workspace" not in (previous / "setup.log").read_text()


@pytest.mark.parametrize("switch", ["--help", "--version"])
def test_display_only_commands_do_not_install_or_write_logs(project, monkeypatch, switch):
    commands = []
    monkeypatch.setattr(setup.subprocess, "call", lambda args: commands.append(args) or 0)
    monkeypatch.setattr(setup, "environment", lambda *_: pytest.fail("installation triggered"))
    assert setup.main([switch]) == 0
    assert commands == [[sys.executable, "-m", "deer_studio", switch]]
    assert not (project / ".deer_studio").exists()


@pytest.mark.parametrize("outcome", [("CUDA driver unavailable",), subprocess.TimeoutExpired("probe", 60),
                                      "nan", "invalid"])
def test_probe_failure_starts_cpu_and_records_reason(project, monkeypatch, outcome):
    profiles, _, detail = launch(monkeypatch, outcomes=[outcome])
    assert profiles == [True, False]
    assert "Using CPU" in detail
    assert detail in (project / ".deer_studio/setup.log").read_text(encoding="utf-8")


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
    assert sum("deer_studio.field_engine" in cmd for cmd in probes) == 2


def test_missing_cuda_package_pin_falls_back_without_guessing_version(project, monkeypatch):
    (project / "requirements-studio-cuda.txt").write_text("xgboost")
    calls, probes, detail = launch(monkeypatch, outcomes=[("XGBoost was built without CUDA.",)])
    assert calls == [True, False] and "Missing XGBoost version" in detail
    assert not any("--force-reinstall" in cmd for cmd in probes)


def test_legacy_linux_avoids_cpu_only_manylinux_wheel(project, monkeypatch):
    monkeypatch.setattr(setup.platform, "libc_ver", lambda: ("glibc", "2.17"))
    calls, _, detail = launch(monkeypatch, "linux", "x86_64")
    assert calls == [False] and "glibc" in detail


@pytest.mark.parametrize("version,exact,compatible", [
    ((3, 9), 1, 1), ((3, 10), 1, 73), ((3, 11), 1, 73), ((3, 12), 73, 73),
    ((3, 13), 1, 73), ((3, 14), 1, 73), ((3, 15), 1, 1),
])
def test_windows_probe_handshake_has_no_setup_side_effects(project, monkeypatch, version, exact, compatible):
    monkeypatch.setattr(setup, "sys", SimpleNamespace(platform="win32", version_info=version, stderr=sys.stderr,
                        maxsize=2**63-1, implementation=SimpleNamespace(name="cpython")))
    monkeypatch.setattr(setup.sysconfig, "get_platform", lambda: "win-amd64")
    monkeypatch.setattr(setup.sysconfig, "get_config_var", lambda _: 0)
    before = list(project.iterdir())
    assert setup.main(["--probe-312"]) == exact
    assert setup.main(["--probe-compatible"]) == compatible
    assert list(project.iterdir()) == before


@pytest.mark.parametrize("problem", ["32bit", "arm", "pypy", "free-threaded", "ensurepip", "venv"])
def test_unusable_python_fails_both_probes_and_regular_setup(project, monkeypatch, problem):
    simulated = SimpleNamespace(platform="win32", version_info=(3, 12), stderr=sys.stderr, executable="bad.exe",
                                maxsize=2**31-1 if problem == "32bit" else 2**63-1,
                                implementation=SimpleNamespace(name="pypy" if problem == "pypy" else "cpython"))
    monkeypatch.setattr(setup, "sys", simulated)
    monkeypatch.setattr(setup.sysconfig, "get_platform", lambda: "win-arm64" if problem == "arm" else "win-amd64")
    monkeypatch.setattr(setup.sysconfig, "get_config_var", lambda _: int(problem == "free-threaded"))
    if problem in {"venv", "ensurepip"}:
        monkeypatch.setitem(sys.modules, problem, None)
    for switch in ("--probe-312", "--probe-compatible"):
        assert setup.main([switch]) == 1
    assert not (project / ".deer_studio").exists()
    with pytest.raises(SystemExit, match="Python 3.12"):
        setup.main(["--cpu"])
    assert "bad.exe" in (project / ".deer_studio/setup.log").read_text()
    assert not (project / ".studio-cpu").exists()


def _old_environment(project, cuda):
    folder = project / (".studio-cuda" if cuda else ".studio-cpu")
    python = folder / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    python.parent.mkdir(parents=True)
    python.touch()
    (folder / "pyvenv.cfg").write_text("home = old-python\n")
    (folder / "requirements.sha256").write_text("a" * 64)
    (folder / "keep.csv").write_bytes(b"personal data")
    return folder, python


@pytest.mark.parametrize("cuda", [False, True])
@pytest.mark.parametrize("issue", ["version", "architecture", "broken", "missing", "timeout", "stub"])
def test_preserves_and_rebuilds_stale_profiles(project, monkeypatch, cuda, issue):
    folder, python = _old_environment(project, cuda)
    workspace = project / ".deer_studio"
    workspace.mkdir()
    (workspace / "analysis").write_bytes(b"original")
    if issue == "version":
        (folder / "pyvenv.cfg").write_text("home = old-python\nversion = 3.9.1\n")
    if issue == "missing":
        python.unlink()
    installs = []

    def run(args, **kwargs):
        if "--probe-venv" in args:
            assert args[0] == str(python) and args[1] == "-I" and kwargs["timeout"] <= 20
            if issue == "timeout":
                raise subprocess.TimeoutExpired(args, 20)
            if issue == "broken":
                raise OSError("missing runtime")
            if issue == "stub":
                return subprocess.CompletedProcess(args, 0, setup.runtime_tag(), "")
            assert issue == "architecture"
            return subprocess.CompletedProcess(args, 73, "CPython 3.12 wrong-architecture", "")
        installs.append(args)
        if args[1:3] == ["-m", "venv"]:
            assert not folder.exists()
            python.parent.mkdir(parents=True)
            python.touch()
            (folder / "pyvenv.cfg").write_text("home = new-python\n")

    monkeypatch.setattr(setup.subprocess, "run", run)
    assert setup.environment(cuda) == str(python)
    assert installs[0] == [sys.executable, "-m", "venv", str(folder)]
    assert installs[1][:4] == [str(python), "-m", "pip", "install"]
    assert (folder / "requirements.sha256").read_text() != "a" * 64
    backup, = project.glob(folder.name + ".backup-*")
    assert (backup / "keep.csv").read_bytes() == b"personal data"
    assert (backup / "requirements.sha256").read_text() == "a" * 64
    assert (workspace / "analysis").read_bytes() == b"original"
    assert str(backup) in (workspace / "setup.log").read_text(encoding="utf-8")


def test_failed_repair_keeps_original_and_never_marks_new_install_ready(project, monkeypatch):
    folder, python = _old_environment(project, False)
    python.unlink()

    def fail(args, **kwargs):
        raise subprocess.CalledProcessError(1, args)

    monkeypatch.setattr(setup.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        setup.environment(False)
    backup, = project.glob(folder.name + ".backup-*")
    assert (backup / "keep.csv").read_bytes() == b"personal data"
    assert not (folder / "requirements.sha256").exists()


def test_repair_never_moves_unrelated_or_active_directory(project, monkeypatch):
    folder, python = _old_environment(project, False)
    python.unlink()
    monkeypatch.setenv("VIRTUAL_ENV", str(folder))
    with pytest.raises(RuntimeError, match="deactivate"):
        setup.environment(False)
    monkeypatch.delenv("VIRTUAL_ENV")
    (folder / "pyvenv.cfg").unlink()
    (folder / "requirements.sha256").unlink()
    with pytest.raises(RuntimeError, match="other files"):
        setup.environment(False)
    assert (folder / "keep.csv").read_bytes() == b"personal data"
    assert not list(project.glob(folder.name + ".backup-*"))


def test_linked_directory_is_not_repaired_or_written_through(project):
    external = project / "external"
    external.mkdir()
    link = project / ".studio-cuda"
    try:
        link.symlink_to(external, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"Directory symlinks unavailable ({exc})")
    with pytest.raises(RuntimeError, match="linked"):
        setup.environment(True)
    assert link.is_symlink() and not list(external.iterdir())
