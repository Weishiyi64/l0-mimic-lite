#!/usr/bin/env bash
# Run inside the prepared Python 3.12 MJLab environment (host or container).
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd -P)"
cd "$ROOT"
export PYTHONPATH="$ROOT/projects/mimic-lite:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 MIMIC_LITE_LOCAL_ASSETS_ONLY=1
export MUJOCO_GL=egl
exec "${MIMIC_LITE_PYTHON:-python}" projects/mimic-lite/scripts/train_emotion_batch.py \
  --recipe l0_emotions_cloud "$@"
