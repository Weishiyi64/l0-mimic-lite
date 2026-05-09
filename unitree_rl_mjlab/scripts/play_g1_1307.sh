#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-/home/shibo/anaconda3/envs/unitree_rl_mjlab/bin/python}"
TASK_ID="${TASK_ID:-Unitree-G1-1307-Checkpoint}"
MOTION_FILE="${MOTION_FILE:-src/assets/motions/g1/1307.npz}"
CHECKPOINT_FILE="${CHECKPOINT_FILE:-models/1307/1307.pt}"
NUM_ENVS="${NUM_ENVS:-1}"
VIEWER="${VIEWER:-auto}"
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
