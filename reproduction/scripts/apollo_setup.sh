#!/usr/bin/env bash
# Isolated, unprivileged environment for the four-V100 Apollo execution service.
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
venv=${APOLLO_VENV:-"$repo/.apollo-venv"}
if [[ "$venv" != /* ]]; then venv="$PWD/$venv"; fi
if [[ $(uname -s) != Linux || $(uname -m) != x86_64 ]]; then
    echo "Apollo setup requires Linux x86_64." >&2
    exit 1
fi
if [[ -n "${APOLLO_SETUP_PYTHON:-}" ]]; then
    interpreter=$APOLLO_SETUP_PYTHON
else
    interpreter=""
    for candidate in python3.12 python3.11 python3; do
        if command -v "$candidate" >/dev/null && "$candidate" -c 'import sys; sys.exit(sys.version_info[:2] not in {(3, 11), (3, 12)})'; then
            interpreter=$candidate
            break
        fi
    done
fi
if [[ -z "$interpreter" ]]; then
    echo "Install Python 3.11 or 3.12 with venv support, or set APOLLO_SETUP_PYTHON." >&2
    exit 1
fi
"$interpreter" - <<'PY'
import os, sys
if sys.version_info[:2] not in {(3, 11), (3, 12)}:
    sys.exit("Apollo requirements are pinned for CPython 3.11 or 3.12.")
libc = os.confstr("CS_GNU_LIBC_VERSION")
if not libc or tuple(map(int, libc.split()[-1].split("."))) < (2, 28):
    sys.exit(f"The CUDA-enabled manylinux wheel requires glibc 2.28 or later (found {libc}).")
PY
if [[ ! -e "$venv" ]]; then
    mkdir -p -- "$venv"
    touch "$venv/.apollo-environment"
elif [[ ! -f "$venv/.apollo-environment" ]]; then
    echo "Choose an unused APOLLO_VENV path. The directory already exists and is not an Apollo environment: $venv" >&2
    exit 1
fi
if [[ ! -x "$venv/bin/python" ]]; then
    "$interpreter" -m venv "$venv"
fi
py="$venv/bin/python"
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
"$py" -m pip install --upgrade "pip==25.2"
"$py" -m pip install --only-binary=:all: --requirement "$repo/requirements-apollo.txt"
"$py" -m pip check
"$py" - <<'PY'
import xgboost
build = xgboost.build_info()
if xgboost.__version__ != "3.0.5" or not build.get("USE_CUDA") or build.get("CUDA_VERSION", [0])[0] != 12:
    raise SystemExit(f"Expected XGBoost 3.0.5 with CUDA 12. Found {xgboost.__version__}: {build}")
print("Installed GPU-capable XGBoost", xgboost.__version__, "built with CUDA", build["CUDA_VERSION"])
PY
"$py" -m pip freeze --all > "$venv/apollo-installed.txt"
echo "Environment ready in $venv. Verify the visible devices with ./apollo.sh doctor --probe."
