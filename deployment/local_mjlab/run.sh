#!/usr/bin/env bash
# By default, code is baked into the image. Persist only data/results/checkpoints
# to avoid host Conda vs container plugin-registry absolute-path collisions.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
REPO="${REPO:-$ROOT}"
DATA_DIR="${DATA_DIR:-$REPO/dataset}"
IMAGE_NAME="${IMAGE_NAME:-l0-mimic-lite:local-cu128}"
GPU="${GPU:-all}"  # GPU=all, GPU=0, GPU=0,1, GPU=none
mkdir -p "$DATA_DIR" "$REPO/checkpoints" "$REPO/outputs" \
  "$REPO/projects/mimic-lite/experiments" "$REPO/.cache/docker_home"
REPO="$(realpath "$REPO")"
DATA_DIR="$(realpath "$DATA_DIR")"

args=(--rm --shm-size=8g \
  --user "$(id -u):$(id -g)" \
  -e HOME=/workspace/container-home \
  -e USER=local \
  -e LOGNAME=local \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
  -e HF_HUB_OFFLINE=1 \
  -e MIMIC_LITE_LOCAL_ASSETS_ONLY=1 \
  -e MUJOCO_GL=egl \
  -e "L0_TRAIN_DATASET=${CONTAINER_DATASET:-/workspace/data/train_dataset}" \
  -v "$DATA_DIR:/workspace/data:rw" \
  -v "$REPO/checkpoints:/workspace/l0_mimic-lite/checkpoints:rw" \
  -v "$REPO/outputs:/workspace/l0_mimic-lite/outputs:rw" \
  -v "$REPO/projects/mimic-lite/experiments:/workspace/l0_mimic-lite/projects/mimic-lite/experiments:rw" \
  -v "$REPO/.cache/docker_home:/workspace/container-home:rw")
if [[ "$GPU" == "all" ]]; then
  args+=(--gpus all)
elif [[ "$GPU" != "none" ]]; then
  args+=(--gpus "\"device=${GPU}\"")
fi
if [[ -t 0 && -t 1 ]]; then
  args+=(-it)
fi
exec docker run "${args[@]}" "$IMAGE_NAME" "$@"
