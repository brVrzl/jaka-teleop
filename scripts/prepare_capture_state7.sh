#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-$HOME/.venvs/embodied-hand-lab/bin/python}"
cd "$ROOT"
ARGS=()
if [[ $# -eq 0 || "${1:-}" == --* ]]; then
  ARGS+=(--latest)
else
  ARGS+=("$1")
  shift
fi
exec env PYTHONPATH=src "$PY" tools/prepare_dh_session.py "${ARGS[@]}" \
  --raw-root "${JAKA_DATA_ROOT:-$HOME/data/jaka_dh_episodes}" \
  --output-root "${JAKA_DERIVED_ROOT:-$HOME/data/jaka_dh_derived}" "$@"
