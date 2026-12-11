#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-$HOME/.venvs/embodied-hand-lab/bin/python}"
cd "$ROOT"
"$PY" tools/capture_state7_guard.py --offline
RT_LIMIT="$(ulimit -r)"
if [[ "$RT_LIMIT" != unlimited ]] && (( RT_LIMIT < 10 )); then
  printf '准备本次启动所需的实时调度额度。\n'
  sudo prlimit --pid "$$" --rtprio=10:10
fi
exec env PYTHONPATH=src "$PY" tools/collect_easy_ready.py "$@"
