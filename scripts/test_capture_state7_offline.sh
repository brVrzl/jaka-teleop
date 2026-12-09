#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-$HOME/.venvs/embodied-hand-lab/bin/python}"
cd "$ROOT"
"$PY" tools/capture_state7_guard.py --offline
PYTHONPATH=src "$PY" -m pytest -c capture_state7_pytest.ini -q
printf 'CURRENT_CAPTURE_STATE7_OFFLINE=PASS\n'
