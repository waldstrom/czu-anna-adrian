#!/usr/bin/env bash
set -eu
root="$(cd -- "$(dirname -- "$0")" && pwd)"
if [[ "${1:-}" == setup ]]; then
  shift
  exec bash "$root/scripts/apollo_setup.sh" "$@"
fi
if [[ -n "${APOLLO_PYTHON:-}" ]]; then
  python="$APOLLO_PYTHON"
elif [[ -x "${APOLLO_VENV:-$root/.apollo-venv}/bin/python" ]]; then
  python="${APOLLO_VENV:-$root/.apollo-venv}/bin/python"
else
  python=python3
fi
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
exec "$python" -m validation_studio.apollo "$@"
