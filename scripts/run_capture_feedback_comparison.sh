#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-$HOME/.venvs/embodied-hand-lab/bin/python}"
SDK="$HOME/.cache/embodied-hand-lab-xrobo/unpacked/opt/apps/roboticsservice/SDK/arm64/libPXREARobotSDK.so"
NATIVE="$HOME/.cache/embodied-hand-lab/state7-native-cache-20261126/jaka_servo_worker"
COMPAT="$ROOT/edg-mode-compat/compat.so"
JAKA_LIB="$ROOT/third_party/jaka_sdk/v2.2.7/linux/python3/aarch64-linux-gnu"
cd "$ROOT"
PYTHONPATH=src "$PY" tools/capture_state7_guard.py
RT_LIMIT="$(ulimit -r)"
if [[ "$RT_LIMIT" != unlimited ]] && (( RT_LIMIT < 10 )); then
  printf 'Run first: sudo prlimit --pid "$$" --rtprio=10:10\n' >&2
  exit 64
fi
mkdir -p "$HOME/data/jaka_dh_diagnostics"
RUN_ROOT="$(mktemp -d "$HOME/data/jaka_dh_diagnostics/comparison-XXXXXX")"
set +e
env -u JAKA_DH_FEEDBACK_CACHE -u JAKA_DH_TARGET_SOCKET -u JAKA_DH_MANUAL_STOP \
  LD_LIBRARY_PATH="$JAKA_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  LD_PRELOAD="$COMPAT" JAKA_EDG_COMPAT_IP=192.168.71.50 JAKA_EDG_COMPAT_CLIENT_IP=192.168.71.19 \
  PYTHONUNBUFFERED=1 PYTHONPATH=src \
  "$PY" tools/quest_jaka_collect_dh_comparison.py \
    --runtime-config configs/data_collection/xrobo_dh8_capture_verified.yaml \
    --xrobo-sdk "$SDK" --native-worker "$NATIVE" --dh-feedback-source native-cache \
    --diagnostic-no-dh-feedback --duration-sec 30 \
    --root "$RUN_ROOT" --task "DH feedback-off control comparison"
RESULT=$?
set -e
"$PY" tools/analyze_capture_feedback_comparison.py --raw-root "$RUN_ROOT"
exit "$RESULT"
