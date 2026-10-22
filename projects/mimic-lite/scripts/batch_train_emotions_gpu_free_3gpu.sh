#!/usr/bin/env bash
# All 32 pending motions; shared queue, one independent job per selected GPU.
set -euo pipefail
for arg in "$@"; do
  case "$arg" in
    --recipe|--recipe=*)
      echo "This entry fixes the 32-motion recipe l0_emotions_gpu_free_3gpu." >&2
      exit 2 ;;
    --gpu|--gpu=*)
      echo "Use --gpus INDEX_OR_UUID ... (default: --gpus 0 1 2)." >&2
      exit 2 ;;
  esac
done

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd -P)"
cd "$ROOT"
DATASET_ROOT="$ROOT/dataset/emotions_gpu_free_20261020/three_gpu/dataset/emotions"
if [[ ! -d "$DATASET_ROOT" ]]; then
  DATASET_ROOT="$ROOT/dataset/emotions"
fi
export PYTHONPATH="$ROOT/projects/mimic-lite:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 MIMIC_LITE_LOCAL_ASSETS_ONLY=1
export MUJOCO_GL=egl
exec "${MIMIC_LITE_PYTHON:-python}" projects/mimic-lite/scripts/train_emotion_batch.py \
  --dataset-root "$DATASET_ROOT" --gpus 0 1 2 "$@" --recipe l0_emotions_gpu_free_3gpu
