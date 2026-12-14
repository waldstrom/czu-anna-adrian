"""Shared bootstrap for the Windows, Linux and macOS launchers. Standard library only."""
import hashlib
import os
from pathlib import Path
import platform
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def environment(cuda):
    label = "CUDA" if cuda else "CPU"
    folder = ROOT / (".studio-cuda" if cuda else ".validation-venv")
    python = folder / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    common = ROOT / "requirements-studio-common.txt"
    requirements = ROOT / ("requirements-studio-cuda.txt" if cuda else "requirements-studio.txt")
    signature = hashlib.sha256(common.read_bytes() + requirements.read_bytes()).hexdigest()
    stamp = folder / "requirements.sha256"
    create = not python.is_file()
    if create:
        print(f"Creating a local {label} environment in {folder}", flush=True)
        subprocess.run([sys.executable, "-m", "venv", str(folder)], check=True)
    if create or not stamp.exists() or stamp.read_text(encoding="ascii").strip() != signature:
        print(f"Installing {label} packages. This can take a few minutes.", flush=True)
        subprocess.run([str(python), "-m", "pip", "install", "--only-binary=:all:",
                        "-r", str(requirements)], check=True)
        # A partial install or missing system library must never count as ready.
        subprocess.run([str(python), "-c", "import xgboost, pandas, pyarrow, sklearn, fastapi, uvicorn"],
                       check=True)
        stamp.write_text(signature, encoding="ascii")
    return str(python)


def main(args):
    if sys.version_info < (3, 10) or sys.maxsize <= 2**32:
        raise SystemExit("Use 64-bit Python 3.10 or newer. Python 3.12 is recommended. See docs/install.md.")
    os.chdir(ROOT)
    if "--help" in args or "-h" in args:
        print("Launcher option --cuda installs a separate NVIDIA environment on Windows x64 or Linux x86-64.",
              flush=True)
        return subprocess.call([sys.executable, "-m", "validation_studio", "--help"])
    cuda = "--cuda" in args
    if cuda and (sys.platform not in {"linux", "win32"} or platform.machine().lower() not in {"amd64", "x86_64"}):
        print("CUDA setup needs Windows x64 or Linux x86-64. Starting on CPU.", flush=True)
        cuda = False
    try:
        if cuda:
            try:
                python = environment(True)
            except (OSError, subprocess.CalledProcessError) as exc:
                print(f"CUDA installation failed ({exc}). See docs/install.md. Trying CPU instead.", flush=True)
                python = environment(False)
        else:
            python = environment(False)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Studio installation failed ({exc}). Check the error above and docs/install.md. "
                         "Install Python 3.12 with pip and venv. On macOS also check libomp.") from exc
    print(f"Launching Deer Studio with {python}", flush=True)
    command = [python, "-m", "validation_studio", "--open", *[arg for arg in args if arg != "--cuda"]]
    if sys.platform == "win32":
        return subprocess.call(command)
    os.execv(python, command)


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except KeyboardInterrupt:
        print("Studio stopped.")
