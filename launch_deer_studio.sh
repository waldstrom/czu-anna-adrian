#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -f scripts/studio_setup.py ]]; then
  echo "Missing scripts/studio_setup.py. Extract the entire Deer Studio ZIP before starting." >&2
  exit 1
fi
unset PYTHONPATH PYTHONHOME
export PYTHONUTF8=1
candidates=(python3.12 python3.13 python3.11 python3.14 python3.10 python3)
if [[ -n "${STUDIO_PYTHON:-}" ]]; then
  candidates=("$STUDIO_PYTHON")
fi
for candidate in "${candidates[@]}"; do
  command -v "$candidate" >/dev/null 2>&1 || continue
  status=0
  "$candidate" -I scripts/studio_setup.py --probe-compatible >/dev/null 2>&1 || status=$?
  if [[ $status == 73 ]]; then
    exec "$candidate" -I scripts/studio_setup.py "$@"
  fi
done
echo "Install 64-bit Python 3.12 with pip and venv or check STUDIO_PYTHON. See docs/install.md." >&2
exit 1
