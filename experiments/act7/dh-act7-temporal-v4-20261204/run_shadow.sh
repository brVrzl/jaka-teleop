#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${JAKA_PROJECT_ROOT:-$(cd "$HERE/../../.." && pwd)}"
export JAKA_PROJECT_ROOT="$ROOT"
BASE="${ACT7_BASE:-$ROOT/outputs/act7}"
PY="${PYTHON:-python3}"
RUNTIME_DEPS="${ACT7_RUNTIME_DEPS:-$BASE/runtime_deps}"
TORCH_CACHE="${ACT7_TORCH_HOME:-$BASE/torch_home}"
mkdir -p "$BASE"
if [[ "$(ulimit -r)" != unlimited ]] && (( $(ulimit -r) < 10 )); then sudo prlimit --pid "$$" --rtprio=10:10; fi
sudo -v
"$PY" "$HERE/prepare.py"
RUN="$(mktemp -d "$BASE/shadow-live-XXXXXXXX")"
export ACT7_SHADOW_DIR="$RUN"
NAME="act7-shadow-$(basename "$RUN")"
IMAGE="${ACT7_IMAGE:-jaka-lerobot-dev:snapshot-before-raw-mount}"
EXPECTED="${ACT7_IMAGE_SHA256:-sha256:150b3af40810b763ce54ecdf8ff927dde3a36b00f5946feb9617ae823f5e8f1e}"
[[ "$(sudo docker image inspect "$IMAGE" --format '{{.Id}}')" == "$EXPECTED" ]] || { echo 'Pinned image mismatch'; exit 1; }
cleanup(){ touch "$RUN/stop"; sudo docker stop -t 10 "$NAME" >/dev/null 2>&1 || true; printf 'SHADOW_OUTPUT=%s\n' "$RUN"; }
trap cleanup EXIT
sudo docker run -d --rm --name "$NAME" --runtime=nvidia --network none --shm-size=1g --user "$(id -u):$(id -g)" \
 -e HOME=/tmp -e USER="$(id -un)" -e LOGNAME="$(id -un)" -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/runtime_deps -e TORCH_HOME=/cache/torch \
 -v "$BASE:/out:ro" -v "$RUNTIME_DEPS:/runtime_deps:ro" -v "$TORCH_CACHE:/cache/torch:ro" \
 -v "$HERE:/shadow:ro" -v "$RUN:$RUN:rw" --entrypoint python "$IMAGE" /shadow/shadow_model.py --input "$RUN" >/dev/null
READY=0
for i in $(seq 1 90); do
 sudo docker logs "$NAME" >"$RUN/model.stdout.txt" 2>&1
 if grep -q SHADOW_MODEL_READY "$RUN/model.stdout.txt"; then READY=1; break; fi
 if [[ "$(sudo docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null || true)" != true ]]; then cat "$RUN/model.stdout.txt"; exit 1; fi
 sleep 1
done
[[ "$READY" == 1 ]] || { cat "$RUN/model.stdout.txt"; exit 1; }
echo 'SHADOW_MODEL_READY; human teleoperation only; model has no network or robot device access.'
echo "SHADOW_OUTPUT=$RUN"
JAKA_DATA_ROOT="$RUN/capture" bash "$HERE/capture_shadow.sh" "$@"
sudo docker logs "$NAME" >"$RUN/model.stdout.txt" 2>&1 || true
"$PY" - "$RUN" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]);f=p/'predictions.jsonl';rows=[json.loads(s) for s in f.read_text().splitlines()] if f.exists() else []
r={'prediction_count':len(rows),'command_authority':False,'status':'recorded_requires_review' if rows else 'NO_VALID_PREDICTIONS','output':str(p)}
(p/'summary.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
PY
