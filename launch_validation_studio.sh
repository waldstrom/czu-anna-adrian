#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
STUDIO_PYTHON="${STUDIO_PYTHON:-python3}"
if ! command -v "$STUDIO_PYTHON" >/dev/null 2>&1; then
  echo "Python 3.10 or newer is required. Install Python, then run this launcher again."
  exit 1
fi
"$STUDIO_PYTHON" -c 'import sys; sys.exit(0 if sys.version_info >= (3,10) else "Python 3.10 or newer is required")'
if [[ ! -x .validation-venv/bin/python ]]; then
  "$STUDIO_PYTHON" -m venv .validation-venv
fi
STUDIO_HASH="$(.validation-venv/bin/python -c 'import hashlib; print(hashlib.sha256(open("requirements-studio.txt","rb").read()).hexdigest())')"
STUDIO_PREVIOUS=""
if [[ -f .validation-venv/requirements.sha256 ]]; then
  STUDIO_PREVIOUS="$(cat .validation-venv/requirements.sha256)"
fi
if [[ "$STUDIO_HASH" != "$STUDIO_PREVIOUS" ]]; then
  .validation-venv/bin/python -m pip install -r requirements-studio.txt
  printf '%s' "$STUDIO_HASH" > .validation-venv/requirements.sha256
fi
exec .validation-venv/bin/python -m validation_studio --open "$@"
