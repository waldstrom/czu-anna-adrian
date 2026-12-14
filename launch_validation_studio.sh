#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ -z "${STUDIO_PYTHON:-}" ]]; then
  if command -v python3.12 >/dev/null 2>&1; then
    STUDIO_PYTHON=python3.12
  else
    STUDIO_PYTHON=python3
  fi
fi
if ! command -v "$STUDIO_PYTHON" >/dev/null 2>&1; then
  echo "Install Python 3.12 with pip and venv, then try again. See docs/install.md."
  exit 1
fi
exec "$STUDIO_PYTHON" scripts/studio_setup.py "$@"
