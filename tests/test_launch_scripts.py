"""Check installation profiles without changing the test runner's own environment."""
from pathlib import Path
import subprocess
import sys

import pytest

from scripts import studio_setup as setup


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "ROOT", tmp_path)
    monkeypatch.chdir(tmp_path)
    for suffix in ("", "-common", "-cuda"):
        (tmp_path / f"requirements-studio{suffix}.txt").write_text(suffix or "cpu")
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


@pytest.mark.parametrize("platform,arch,flag,expected", [
    ("linux", "x86_64", False, [False]),
    ("linux", "x86_64", True, [True]),
    ("win32", "AMD64", True, [True]),
    ("darwin", "arm64", True, [False]),
    ("linux", "aarch64", True, [False]),
])
def test_forward_server_options_and_only_opt_in_to_cuda(project, monkeypatch, platform, arch, flag, expected):
    profiles, commands = [], []
    monkeypatch.setattr(setup.sys, "platform", platform)
    monkeypatch.setattr(setup.platform, "machine", lambda: arch)
    monkeypatch.setattr(setup, "environment", lambda cuda: profiles.append(cuda) or "local python")
    monkeypatch.setattr(setup.os, "execv", lambda exe, command: commands.append(command))
    monkeypatch.setattr(setup.subprocess, "call", lambda command: commands.append(command))
    options = ["--port", "8766", "--data-dir", "a local directory"]
    setup.main(options + (["--cuda"] if flag else []))
    assert profiles == expected
    assert commands == [["local python", "-m", "validation_studio", "--open", *options]]


def test_cuda_install_failure_uses_separate_cpu_environment(project, monkeypatch):
    profiles = []

    def environment(cuda):
        profiles.append(cuda)
        if cuda:
            raise subprocess.CalledProcessError(1, "install")
        return "local cpu"

    monkeypatch.setattr(setup.sys, "platform", "win32")
    monkeypatch.setattr(setup.platform, "machine", lambda: "AMD64")
    monkeypatch.setattr(setup, "environment", environment)
    monkeypatch.setattr(setup.subprocess, "call", lambda command: command[0])
    assert setup.main(["--cuda"]) == "local cpu"
    assert profiles == [True, False]
