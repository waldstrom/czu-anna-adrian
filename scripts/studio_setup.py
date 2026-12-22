"""Shared bootstrap for Windows, Linux and macOS. Standard library only."""
from datetime import datetime
import hashlib
import math
import os
from pathlib import Path
import platform
import re
import stat
import subprocess
import sys
import sysconfig


ROOT = Path(__file__).resolve().parents[1]
PROBE_OK = 73


def runtime_problem(*, exact=False, tools=False):
    version = sys.version_info[:2]
    if sys.implementation.name != "cpython" or sys.maxsize <= 2**32:
        return "Studio needs 64-bit CPython."
    if exact and version != (3, 12):
        return "This interpreter is not Python 3.12."
    if not (3, 10) <= version <= (3, 14):
        return "Use standard Python 3.10 to 3.14. Python 3.12 is recommended."
    if sys.platform == "win32" and sysconfig.get_platform() != "win-amd64":
        return "Use the Windows x64 installer."
    if sysconfig.get_config_var("Py_GIL_DISABLED") in (1, "1"):
        return "Install the standard build of Python. Free-threaded builds are unsupported."
    if tools:
        try:
            import ensurepip
            import venv
            ensurepip.version()
            venv.EnvBuilder(with_pip=True)
        except (ImportError, AttributeError, OSError, ValueError) as exc:
            return f"Python needs working venv and ensurepip modules ({exc})."
    return None


def runtime_tag():
    # Patch upgrades keep the same wheel ABI. A change of minor version,
    # architecture or platform needs a separate package installation.
    return f"CPython {sys.version_info[0]}.{sys.version_info[1]} {sysconfig.get_platform()}"


def probe(args):
    """Read-only launcher handshake. A stub returning zero must never pass."""
    cached = args[0] == "--probe-venv"
    problem = runtime_problem(exact=args[0] == "--probe-312", tools=not cached)
    if problem:
        print(problem, file=sys.stderr)
        return 1
    if cached:
        if len(args) != 2 or sys.prefix == sys.base_prefix or not os.path.samefile(sys.prefix, args[1]):
            print("The cached interpreter points outside its environment.", file=sys.stderr)
            return 1
        import pip  # A changed system Python can leave a venv without its packages.
    print(runtime_tag())
    return PROBE_OK


def log(message):
    print(message, flush=True)
    try:
        folder = ROOT / ".deer_studio"
        previous = ROOT / ".validation_studio"
        if not (folder / "field").exists() and (previous / "field").is_dir():
            folder = previous
        folder.mkdir(exist_ok=True)
        with (folder / "setup.log").open("a", encoding="utf-8") as stream:
            stream.write(f"{datetime.now().isoformat(timespec='seconds')} {message}\n")
    except OSError:
        # A read-only checkout can still launch a prepared environment.
        pass


def _linked(path):
    """Include Windows junctions on Python versions before Path.is_junction."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0)
                                               & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _cached_problem(python):
    if not python.is_file():
        return "The cached Python executable is missing."
    try:
        result = subprocess.run([str(python), "-I", str(Path(__file__).resolve()),
                                 "--probe-venv", str(python.parent.parent)],
                                capture_output=True, text=True, errors="replace", timeout=20)
    except (OSError, subprocess.SubprocessError) as exc:
        return f"Could not start the cached Python ({exc})."
    if result.returncode != PROBE_OK:
        detail = " ".join(result.stderr.split())[-400:]
        return f"Cached Python check failed with code {result.returncode}. {detail}"
    if result.stdout.strip() != runtime_tag():
        return f"Found {result.stdout.strip()[:100]}, expected {runtime_tag()}."
    return None


def _prepare_cache(folder, python, stamp, label):
    # bin/python itself is usually a symlink in a normal Unix venv.
    config = folder / "pyvenv.cfg"
    if any(_linked(path) for path in (folder, python.parent, config, stamp, folder / "lib")):
        raise RuntimeError(f"{folder} contains a linked environment path. Choose a local project folder.")
    if not folder.exists():
        return True
    if not folder.is_dir() or os.path.ismount(folder):
        raise RuntimeError(f"Choose an ordinary local directory for {folder}.")
    if not any(folder.iterdir()):
        return True
    # A Studio stamp identifies an older completed installation. A standard
    # venv configuration also covers interrupted and manual installations.
    settings = config.read_text(encoding="utf-8", errors="replace") if config.is_file() else ""
    stamped = stamp.is_file() and re.fullmatch(rb"[a-f0-9]{64}", stamp.read_bytes().strip())
    if not (re.search(r"(?m)^home\s*=\s*\S+", settings) or (stamped and python.parent.is_dir())):
        raise RuntimeError(f"{folder} contains other files. Rename it before launching Studio.")
    # A Unix venv may contain a generic symlink to python3. After a system
    # upgrade that link can resolve successfully to the wrong minor version.
    version = re.search(r"(?m)^version\s*=\s*(\d+\.\d+)\b", settings)
    if version and version[1] != f"{sys.version_info[0]}.{sys.version_info[1]}":
        reason = f"Environment created with Python {version[1]}, expected {runtime_tag()}."
    else:
        reason = _cached_problem(python)
    if reason is None:
        return False
    for active in (sys.prefix, os.environ.get("VIRTUAL_ENV")):
        if active and Path(active).resolve().is_relative_to(folder.resolve()):
            raise RuntimeError(f"{reason} Close or deactivate {folder} and start from system Python.")
    backup = folder.with_name(folder.name + datetime.now().strftime(".backup-%Y%m%d-%H%M%S-%f"))
    log(f"{label} environment needs repair. {reason}")
    if os.path.lexists(backup):
        raise RuntimeError(f"Backup already exists at {backup}. Retry setup.")
    try:
        folder.rename(backup)
    except OSError as exc:
        raise RuntimeError(f"Could not preserve {folder} ({exc}). Close Studio and retry.") from exc
    log(f"Preserved the previous {label} environment in {backup}.")
    return True


def environment(cuda):
    label = "CUDA" if cuda else "CPU"
    folder = ROOT / (".studio-cuda" if cuda else ".studio-cpu")
    python = folder / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    common = ROOT / "requirements-studio-common.txt"
    requirements = ROOT / ("requirements-studio-cuda.txt" if cuda else "requirements-studio.txt")
    signature = hashlib.sha256(common.read_bytes() + requirements.read_bytes()).hexdigest()
    stamp = folder / "requirements.sha256"
    create = _prepare_cache(folder, python, stamp, label)
    if create:
        log(f"Creating a local {label} environment in {folder}")
        subprocess.run([sys.executable, "-m", "venv", str(folder)], check=True)
    if create or not stamp.exists() or stamp.read_bytes().strip() != signature.encode("ascii"):
        log(f"Installing {label} packages. This can take a few minutes.")
        subprocess.run([str(python), "-m", "pip", "install", "--only-binary=:all:",
                        "-r", str(requirements)], check=True)
        # A partial install or missing system library must never count as ready.
        subprocess.run([str(python), "-c", "import xgboost, pandas, pyarrow, sklearn, fastapi, uvicorn, openpyxl"],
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
        probe = subprocess.run([python, "-m", "deer_studio.field_engine", "cuda"],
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
    if args and args[0] in ("--probe-312", "--probe-compatible", "--probe-venv"):
        return probe(args)
    problem = runtime_problem(tools=True)
    if problem:
        log(f"Cannot use {sys.executable} ({platform.python_version()}). {problem}")
        raise SystemExit("Install 64-bit Python 3.12 with pip and venv. See docs/install.md.")
    os.chdir(ROOT)
    if "--version" in args:
        return subprocess.call([sys.executable, "-m", "deer_studio", "--version"])
    if "--help" in args or "-h" in args:
        print("Deer Studio launcher options\n"
              "  --cpu          Skip the automatic NVIDIA check on Windows x64 and Linux x86-64.\n"
              "  --cuda         Try NVIDIA acceleration directly, with CPU fallback.\n"
              "  --setup-only   Install and test the environment without starting the server.\n"
              "  --no-open      Start the server without opening a browser.\n", flush=True)
        return subprocess.call([sys.executable, "-m", "deer_studio", "--help"])
    log(f"Using CPython {platform.python_version()} ({sysconfig.get_platform()}) at {sys.executable}")
    if "--cpu" in args and "--cuda" in args:
        raise SystemExit("Choose either --cpu or --cuda, or omit both for automatic detection.")
    if "--no-open" in args and "--open" in args:
        raise SystemExit("Choose either --open or --no-open.")
    if sys.platform == "darwin":
        log("macOS support is limited and untested. Using CPU only.")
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
        except (OSError, subprocess.SubprocessError, RuntimeError, ValueError) as exc:
            log(f"CPU setup failed ({exc}).")
            raise SystemExit("Check the error above and docs/install.md. Install Python 3.12 with pip "
                             "and venv. On macOS also check libomp.") from exc
    if "--setup-only" in args:
        profile = "CUDA" if cuda else "CPU"
        log(f"Checking Deer Studio imports and {profile} training and prediction.")
        try:
            subprocess.run([python, "-c", "import deer_studio.server, pyarrow, uvicorn, openpyxl"],
                           check=True, timeout=90)
            if not cuda:  # CUDA already passed the fit and prediction check above.
                subprocess.run([python, "-m", "deer_studio.field_engine", "cpu"], check=True,
                               timeout=60, stdout=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError) as exc:
            log(f"Deer Studio setup check failed ({exc}). See docs/install.md.")
            return 1
        log(f"Deer Studio is ready for {profile} training and prediction. Start the launcher without --setup-only.")
        return 0
    log(f"Launching Deer Studio with {python}")
    command = [python, "-m", "deer_studio"]
    if "--no-open" not in args:
        command.append("--open")
    command.extend(arg for arg in args if arg not in ("--cuda", "--cpu", "--open", "--no-open"))
    env = dict(os.environ, DEER_STUDIO_PROFILE="cuda" if cuda else "cpu", DEER_STUDIO_SETUP_DETAIL=detail)
    if sys.platform == "win32":
        return subprocess.call(command, env=env)
    os.execve(python, command, env)


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except KeyboardInterrupt:
        print("Studio stopped.")
