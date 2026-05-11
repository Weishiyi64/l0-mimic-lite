#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-/home/shibo/anaconda3/envs/unitree_rl_mjlab/bin/python}"
TASK_ID="${TASK_ID:-L0_V2-Stage-I}"
MOTION_FILE="${MOTION_FILE:-src/assets/motions/l0_v2/dance1_subject2_mjlab_aligned_zdown_3cm.npz}"
LOG_ROOT="${LOG_ROOT:-logs/rsl_rl/l0_v2_tracking}"
CHECKPOINT_FILE="${CHECKPOINT_FILE:-}"
NUM_ENVS="${NUM_ENVS:-1}"
VIEWER="${VIEWER:-auto}"
DEVICE="${DEVICE:-}"

if [ ! -f "$MOTION_FILE" ]; then
  echo "Motion file not found: $MOTION_FILE" >&2
  exit 1
fi

if [ -z "$CHECKPOINT_FILE" ]; then
  CHECKPOINT_FILE="$(
    find "$LOG_ROOT" -maxdepth 2 -name 'model_*.pt' -printf '%T@ %p\n' \
      | awk 'BEGIN { best = -1; path = "" } { time = $1; sub(/^[^ ]+ /, ""); if (time > best) { best = time; path = $0 } } END { print path }'
  )"
fi

if [ -z "$CHECKPOINT_FILE" ] || [ ! -f "$CHECKPOINT_FILE" ]; then
  echo "Checkpoint file not found. Set CHECKPOINT_FILE=/path/to/model.pt" >&2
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
