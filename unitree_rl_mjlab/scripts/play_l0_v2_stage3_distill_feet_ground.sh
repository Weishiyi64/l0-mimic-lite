#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-/home/shibo/anaconda3/envs/unitree_rl_mjlab/bin/python}"
TASK_ID="${TASK_ID:-L0_V2-Stage-III-Distill}"
RUN_DIR="${RUN_DIR:-logs/rsl_rl/l0_v2_tracking/2026-05-13_19-47-28_stage3_distill_feet_ground}"
CHECKPOINT_FILE="${CHECKPOINT_FILE:-$RUN_DIR/model_9999.pt}"
MOTION_FILE="${MOTION_FILE:-src/assets/motions/l0_v2/dance1_subject2_feet_ground_best_mjlab_footlock_smooth.npz}"
NUM_ENVS="${NUM_ENVS:-1}"
VIEWER="${VIEWER:-native}"
DEVICE="${DEVICE:-}"

if [ ! -f "$MOTION_FILE" ]; then
  echo "Motion file not found: $MOTION_FILE" >&2
  exit 1
fi

if [ ! -f "$CHECKPOINT_FILE" ]; then
  echo "Checkpoint file not found: $CHECKPOINT_FILE" >&2
  exit 1
fi

mkdir -p /tmp/unitree_rl_mjlab_mplconfig
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/unitree_rl_mjlab_mplconfig}"

cmd=(
  "$PYTHON_BIN" scripts/play.py "$TASK_ID"
  --motion-file="$MOTION_FILE"
  --checkpoint-file="$CHECKPOINT_FILE"
  --num-envs="$NUM_ENVS"
  --viewer="$VIEWER"
)

if [ -n "$DEVICE" ]; then
  cmd+=(--device="$DEVICE")
fi

cmd+=("$@")

printf 'Running:'
printf ' %q' "${cmd[@]}"
printf '\n'
exec "${cmd[@]}"
