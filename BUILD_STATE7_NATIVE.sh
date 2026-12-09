#!/usr/bin/env bash
set -euo pipefail

root="${1:-$(pwd)}"
root="$(cd "$root" && pwd)"
build="$root/build/state7_native_cache"
binary="$build/jaka_servo_worker"

cmake -S "$root/native/jaka_servo_worker" \
  -B "$build" \
  -DCMAKE_BUILD_TYPE=Release
cmake --build "$build" -j

test -x "$binary"
grep -aFq JAKA_DH_FEEDBACK_CACHE "$binary"

echo "STATE7_NATIVE_BUILD=PASS"
echo "NATIVE=$binary"
