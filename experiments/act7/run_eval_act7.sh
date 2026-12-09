#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${JAKA_PROJECT_ROOT:-$(cd "$HERE/../.." && pwd)}"
BASE="${ACT7_BASE:-$ROOT/outputs/act7}"
PY="${PYTHON:-python3}"
DATASET="${JAKA_DATASET_ROOT:-$ROOT/data/act7_first}"
DATA_MOUNT_ROOT="${ACT7_DATA_MOUNT_ROOT:-$DATASET}"
RUNTIME_DEPS="${ACT7_RUNTIME_DEPS:-$BASE/runtime_deps}"
TORCH_CACHE="${ACT7_TORCH_HOME:-$BASE/torch_home}"
mkdir -p "$BASE"
IMAGE="${ACT7_IMAGE:-jaka-lerobot-dev:snapshot-before-raw-mount}"
EXPECTED="${ACT7_IMAGE_SHA256:-sha256:150b3af40810b763ce54ecdf8ff927dde3a36b00f5946feb9617ae823f5e8f1e}"
[[ "$(sudo docker image inspect "$IMAGE" --format '{{.Id}}')" == "$EXPECTED" ]] || { echo 'Pinned image mismatch'; exit 1; }
printf '%s  %s\n' f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec "$TORCH_CACHE/hub/checkpoints/resnet18-f37072fd.pth" | sha256sum --check
# Refuse a second simultaneous launch of this trial.
if sudo docker ps --format '{{.Names}}' | grep -q '^jaka-act7-trial-'; then
  echo 'An ACT7 trial is already running; inspect it before launching another.' >&2
  exit 1
fi
COMMON=(--runtime=nvidia --network none --shm-size=4g --user "$(id -u):$(id -g)"
 -e "ACT7_EVAL_RUN=${ACT7_EVAL_RUN:-run_20261128_042324_17099}"
 -e "ACT7_EVAL_STEPS=${ACT7_EVAL_STEPS:-60000,100000}"
 -e "JAKA_DATASET_ROOT=$DATASET"
 -e HOME=/tmp -e USER="$(id -un)" -e LOGNAME="$(id -un)" -e PYTHONDONTWRITEBYTECODE=1
 -e PYTHONPATH=/runtime_deps -e TORCH_HOME=/cache/torch
 -e TORCHINDUCTOR_CACHE_DIR=/tmp/act7_inductor -e TRITON_CACHE_DIR=/tmp/act7_triton
 -v "$DATA_MOUNT_ROOT:$DATA_MOUNT_ROOT:ro" -v "$BASE:/out:rw" -v "$HERE:/act7:ro"
 -v "$RUNTIME_DEPS:/runtime_deps:ro" -v "$TORCH_CACHE:/cache/torch:ro")
sudo docker run --rm "${COMMON[@]}" --entrypoint python "$IMAGE" -c 'import h5py,numpy,torch,torchvision,importlib.metadata; from lerobot.policies.act.modeling_act import ACTPolicy; assert importlib.metadata.version("lerobot")=="0.6.2"; assert torch.cuda.is_available(); print("DEPENDENCIES_GPU=PASS",h5py.__version__,numpy.__version__,torch.__version__,torch.cuda.get_device_name(0))'

sudo docker run --rm "${COMMON[@]}" --entrypoint python "$IMAGE" /act7/eval_act7.py
