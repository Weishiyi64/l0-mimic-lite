#!/usr/bin/env bash
# Common entry for the three independent single-GPU platforms.
set -euo pipefail
case "${1:-}" in
  1|2|3) PLATFORM="$1"; shift ;;
  -h|--help)
    echo "Usage: $0 {1|2|3} [--gpu 0] [--prepare-only | --run-prepared] [batch options]"
    echo "Use --help after the platform number to show all batch options."
    exit 0 ;;
  *)
    echo "Usage: $0 {1|2|3} [batch options]" >&2
    exit 2 ;;
esac

for arg in "$@"; do
  case "$arg" in
    --recipe|--recipe=*)
      echo "The platform fixes its motion recipe; select the corresponding platform entry." >&2
      exit 2 ;;
    --gpus|--gpus=*)
      echo "Each GPU-free platform uses one GPU. Use --gpu INDEX_OR_UUID." >&2
      exit 2 ;;
  esac
done

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd -P)"
cd "$ROOT"
DATASET_ROOT="$ROOT/dataset/emotions_gpu_free_20261020/platform_${PLATFORM}/dataset/emotions"
if [[ ! -d "$DATASET_ROOT" ]]; then
  # On the destination machine, the platform's dataset/ may be placed at
  # the repository root. The fixed recipe still selects only its assignments.
  DATASET_ROOT="$ROOT/dataset/emotions"
fi
export PYTHONPATH="$ROOT/projects/mimic-lite:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 MIMIC_LITE_LOCAL_ASSETS_ONLY=1
export MUJOCO_GL=egl
exec "${MIMIC_LITE_PYTHON:-python}" projects/mimic-lite/scripts/train_emotion_batch.py \
  --dataset-root "$DATASET_ROOT" "$@" --recipe "l0_emotions_gpu_free_platform${PLATFORM}"
