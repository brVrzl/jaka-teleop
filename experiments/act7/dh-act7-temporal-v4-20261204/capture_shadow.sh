#!/usr/bin/env bash
set -euo pipefail
ROOT="${JAKA_PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
PY="${PYTHON:-python3}"
cd "$ROOT"
"$PY" tools/capture_state7_guard.py --offline
NATIVE="$("$PY" tools/capture_state7_guard.py --root "$ROOT" --print-worker)"
RT_LIMIT="$(ulimit -r)"
if [[ "$RT_LIMIT" != unlimited ]] && (( RT_LIMIT < 10 )); then
  printf 'Run first: sudo prlimit --pid "$$" --rtprio=10:10\n' >&2
  exit 64
fi
SDK="$HOME/.cache/embodied-hand-lab-xrobo/unpacked/opt/apps/roboticsservice/SDK/arm64/libPXREARobotSDK.so"
SDKROOT="$ROOT/third_party/jaka_sdk/v2.2.7/linux"
LIB="$SDKROOT/python3/aarch64-linux-gnu"
SOURCE="$ROOT/tools/dh_feedback_refresh.cpp"
SOURCE_HASH="$(sha256sum "$SOURCE" | cut -d' ' -f1)"
CACHE="$HOME/.cache/embodied-hand-lab/dh-feedback-refresh-$SOURCE_HASH"
if [[ ! -x "$CACHE/refresh" ]]; then
  mkdir -p "$CACHE"
  g++ -std=c++17 "$SOURCE" -I "$SDKROOT/c_cpp/inc_of_c++" \
    -L "$LIB" -Wl,-rpath,"$LIB" -ljakaAPI -pthread -o "$CACHE/refresh"
fi
# Refresh only the three existing input signals before teleoperation starts.
# Do not run this launcher while another robot session is active.
LD_LIBRARY_PATH="$LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" timeout 20s "$CACHE/refresh" 192.168.71.50
printf 'SELECTED_ASYNC_WORKER=%s\n' "$NATIVE"
exec env -u JAKA_DH_FEEDBACK_CACHE -u JAKA_DH_TARGET_SOCKET -u JAKA_DH_MANUAL_STOP \
  LD_LIBRARY_PATH="$LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  LD_PRELOAD="$ROOT/edg-mode-compat/compat.so" \
  JAKA_EDG_COMPAT_IP=192.168.71.50 JAKA_EDG_COMPAT_CLIENT_IP=192.168.71.19 \
  PYTHONUNBUFFERED=1 PYTHONPATH=src \
  "$PY" "$(dirname "${BASH_SOURCE[0]}")/capture_shadow.py" \
    --runtime-config configs/data_collection/xrobo_dh8_capture_verified.yaml \
    --xrobo-sdk "$SDK" --native-worker "$NATIVE" --dh-feedback-source native-cache \
    --duration-sec "${JAKA_DURATION_SEC:-60}" \
    --root "${JAKA_DATA_ROOT:-$HOME/data/jaka_dh_episodes}" \
    --task "${JAKA_TASK:-Pick up a vegetable and place it in the box}" "$@"
