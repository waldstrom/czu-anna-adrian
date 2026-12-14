"""Shared bootstrap for Windows, Linux and macOS. Standard library only."""
from datetime import datetime
import hashlib
import math
import os
from pathlib import Path
import platform
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def log(message):
    print(message, flush=True)
    try:
        folder = ROOT / ".validation_studio"
        folder.mkdir(exist_ok=True)
        with (folder / "setup.log").open("a", encoding="utf-8") as stream:
            stream.write(f"{datetime.now().isoformat(timespec='seconds')} {message}\n")
    except OSError:
        # A read-only checkout can still launch a prepared environment.
        pass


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
        log(f"Creating a local {label} environment in {folder}")
        subprocess.run([sys.executable, "-m", "venv", str(folder)], check=True)
    if create or not stamp.exists() or stamp.read_text(encoding="ascii").strip() != signature:
        log(f"Installing {label} packages. This can take a few minutes.")
        subprocess.run([str(python), "-m", "pip", "install", "--only-binary=:all:",
                        "-r", str(requirements)], check=True)
        # A partial install or missing system library must never count as ready.
        subprocess.run([str(python), "-c", "import xgboost, pandas, pyarrow, sklearn, fastapi, uvicorn"],
                       check=True)
        stamp.write_text(signature, encoding="ascii")
    return str(python)


def cuda_candidate(args):
    """Inventory is a reason to attempt a CUDA fit, never proof it will work."""
    if "--cpu" in args:
        return False, "CPU requested with --cpu."
    if sys.platform not in {"linux", "win32"} or platform.machine().lower() not in {"amd64", "x86_64"}:
        return False, "CUDA setup supports Windows x64 and Linux x86-64. Using CPU."
    if "--cuda" in args:
        return True, "CUDA setup requested with --cuda."
    if os.environ.get("CUDA_VISIBLE_DEVICES", "0").strip() in ("", "-1"):
        return False, "CUDA_VISIBLE_DEVICES hides all GPUs. Using CPU."
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                                timeout=5, check=True, capture_output=True, text=True, errors="replace")
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"Could not query nvidia-smi ({exc}). Using CPU. Use --cuda to try CUDA directly."
    cards = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if not cards:
        return False, "No NVIDIA cards reported. Using CPU."
    return True, f"Detected {len(cards)} NVIDIA GPU(s), including {cards[0]}. Trying CUDA first."


def cuda_environment():
    if sys.platform == "linux":
        libc, version = platform.libc_ver()
        if libc == "glibc" and version and tuple(map(int, version.split(".")[:2])) < (2, 28):
            raise RuntimeError("The GPU wheel needs glibc 2.28 or newer.")
    python = environment(True)
    # Even a cached environment must pass today's driver, device and CUDA
    # build checks. Native crashes are isolated from this launcher.
    for attempt in range(2):
        log("Checking XGBoost CUDA support with a small fit and prediction.")
        probe = subprocess.run([python, "-m", "validation_studio.field_engine", "cuda"],
                               env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                                        MKL_NUM_THREADS="1"), timeout=60, capture_output=True,
                               text=True, errors="replace")
        if probe.returncode == 0:
            try:
                if math.isfinite(float(probe.stdout.strip())):
                    return python
            except ValueError:
                pass
            raise RuntimeError("CUDA check returned an invalid result.")
        detail = " ".join(probe.stderr.split()) or f"CUDA check exited with code {probe.returncode}."
        if "No visible GPU is found" in detail:
            # XGBoost can also emit a misleading 'not compiled with CUDA'
            # warning here, even though build_info() passed in the probe.
            raise RuntimeError("No GPU visible to XGBoost. Check CUDA_VISIBLE_DEVICES and the NVIDIA driver.")
        if attempt or "built without CUDA" not in detail:
            raise RuntimeError(detail[:500])
        # A previous CPU-only installation may have overwritten the native
        # library even though pip still considers the full package installed.
        log("Found a CPU-only library in .studio-cuda. Reinstalling full XGBoost once.")
        lines = (ROOT / "requirements-studio-cuda.txt").read_text(encoding="utf-8").splitlines()
        spec = next((line for line in lines if line.startswith("xgboost==")), None)
        if spec is None:
            raise RuntimeError("Missing XGBoost version in requirements-studio-cuda.txt.")
        subprocess.run([python, "-m", "pip", "install", "--only-binary=:all:",
                        "--force-reinstall", "--no-deps", spec], check=True)


def main(args):
    if sys.version_info < (3, 10) or sys.maxsize <= 2**32:
        raise SystemExit("Use 64-bit Python 3.10 or newer. Python 3.12 is recommended. See docs/install.md.")
    os.chdir(ROOT)
    if "--help" in args or "-h" in args:
        print("Launchers try NVIDIA CUDA automatically on Windows x64 and Linux x86-64. "
              "Use --cpu to skip CUDA or --cuda to try it without hardware detection.", flush=True)
        return subprocess.call([sys.executable, "-m", "validation_studio", "--help"])
    if "--cpu" in args and "--cuda" in args:
        raise SystemExit("Choose either --cpu or --cuda, or omit both for automatic detection.")
    cuda, detail = cuda_candidate(args)
    log(detail)
    if cuda:
        try:
            python = cuda_environment()
            detail = "CUDA verified by an XGBoost fit and prediction in .studio-cuda."
            log(detail)
        except (OSError, subprocess.SubprocessError, RuntimeError, ValueError) as exc:
            detail = f"CUDA setup or verification failed ({exc}). Using CPU. See docs/install.md."
            log(detail)
            cuda = False
    if not cuda:
        try:
            python = environment(False)
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            log(f"CPU setup failed ({exc}).")
            raise SystemExit("Check the error above and docs/install.md. Install Python 3.12 with pip "
                             "and venv. On macOS also check libomp.") from exc
    log(f"Launching Deer Studio with {python}")
    command = [python, "-m", "validation_studio", "--open",
               *[arg for arg in args if arg not in ("--cuda", "--cpu")]]
    env = dict(os.environ, DEER_STUDIO_PROFILE="cuda" if cuda else "cpu", DEER_STUDIO_SETUP_DETAIL=detail)
    if sys.platform == "win32":
        return subprocess.call(command, env=env)
    os.execve(python, command, env)


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except KeyboardInterrupt:
        print("Studio stopped.")
