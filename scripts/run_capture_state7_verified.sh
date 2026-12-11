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
for dependency in "$SDK" "$COMPAT" "$JAKA_LIB/libjakaAPI.so"; do
  [[ -f "$dependency" ]] || { printf 'Missing: %s\n' "$dependency" >&2; exit 64; }
done
[[ -x "$NATIVE" ]] || { printf 'Selected worker is not executable\n' >&2; exit 64; }
RT_LIMIT="$(ulimit -r)"
if [[ "$RT_LIMIT" != unlimited ]] && (( RT_LIMIT < 10 )); then
  printf 'Run first in this terminal: sudo prlimit --pid "$$" --rtprio=10:10\n' >&2
  exit 64
fi
exec env -u JAKA_DH_FEEDBACK_CACHE -u JAKA_DH_TARGET_SOCKET -u JAKA_DH_MANUAL_STOP \
  LD_LIBRARY_PATH="$JAKA_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  LD_PRELOAD="$COMPAT" JAKA_EDG_COMPAT_IP=192.168.71.50 JAKA_EDG_COMPAT_CLIENT_IP=192.168.71.19 \
  PYTHONUNBUFFERED=1 PYTHONPATH=src \
  "$PY" tools/quest_jaka_collect_dh_state7.py \
    --runtime-config configs/data_collection/xrobo_dh8_capture_verified.yaml \
    --xrobo-sdk "$SDK" --native-worker "$NATIVE" --dh-feedback-source native-cache \
    --root "${JAKA_DATA_ROOT:-$HOME/data/jaka_dh_episodes}" \
    --duration-sec "${JAKA_DURATION_SEC:-60}" \
    --task "${JAKA_TASK:-Pick up a vegetable and place it in the box}"
