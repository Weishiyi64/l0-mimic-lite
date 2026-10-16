#!/usr/bin/env bash
# Independent per-motion fine-tunes: affectionate, angry, calm, curious, excited.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd -P)"
set +u
source "${CONDA_SH:-/home/luvbot/miniconda3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-active_adaption}"
set -u
cd "$ROOT"
export PYTHONPATH="$ROOT/projects/mimic-lite:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 MIMIC_LITE_LOCAL_ASSETS_ONLY=1
export MUJOCO_GL=egl
exec python "$ROOT/projects/mimic-lite/scripts/train_emotion_batch.py" \
  --recipe l0_emotions_primary "$@"
