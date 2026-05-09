#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-/home/shibo/anaconda3/envs/unitree_rl_mjlab/bin/python}"
TASK_ID="${TASK_ID:-L0_V2-Stage-I}"
MOTION_FILE="${MOTION_FILE:-src/assets/motions/l0_v2/dance1_subject2_mjlab_aligned_zdown_3cm.npz}"
CHECKPOINT_FILE="${CHECKPOINT_FILE:-logs/rsl_rl/l0_v2_tracking/2026-05-02_15-40-19/model_30000.pt}"
NUM_ENVS="${NUM_ENVS:-1}"
VIEWER="${VIEWER:-auto}"

mkdir -p /tmp/unitree_rl_mjlab_mplconfig
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/unitree_rl_mjlab_mplconfig}"

exec "$PYTHON_BIN" scripts/play.py "$TASK_ID" \
  --motion-file="$MOTION_FILE" \
  --checkpoint-file="$CHECKPOINT_FILE" \
  --num-envs="$NUM_ENVS" \
  --viewer="$VIEWER" \
  "$@"
