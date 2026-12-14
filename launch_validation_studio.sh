#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ -z "${STUDIO_PYTHON:-}" ]]; then
  for candidate in python3.12 python3.13 python3.11 python3.14 python3.10 python3; do
    command -v "$candidate" >/dev/null 2>&1 || continue
    status=0
    "$candidate" -I scripts/studio_setup.py --probe-compatible >/dev/null 2>&1 || status=$?
    if [[ $status == 73 ]]; then
      STUDIO_PYTHON=$candidate
      break
    fi
  done
fi
if [[ -z "${STUDIO_PYTHON:-}" ]] || ! command -v "$STUDIO_PYTHON" >/dev/null 2>&1; then
  echo "Install 64-bit Python 3.12 with pip and venv or check STUDIO_PYTHON. See docs/install.md." >&2
  exit 1
fi
exec "$STUDIO_PYTHON" -I scripts/studio_setup.py "$@"
