#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

RUN_DIR="${RUN_DIR:?Set RUN_DIR=/path/to/stage2/run}"
ITERATIONS="${ITERATIONS:-40000 50000 60000}"
POLL_SEC="${POLL_SEC:-300}"
TASK_ID="${TASK_ID:-L0_V2-Stage-II}"
MOTION_FILE="${MOTION_FILE:-src/assets/motions/l0_v2/dance1_subject2_mjlab_aligned_zdown_3cm.npz}"
OUT_ROOT="${OUT_ROOT:-logs/l0_v2_stage2_recovery_eval}"
NUM_ENVS="${NUM_ENVS:-64}"
STEPS="${STEPS:-1500}"
VIDEO="${VIDEO:-1}"
VIDEO_STEPS="${VIDEO_STEPS:-1500}"
DEVICE="${DEVICE:-cuda:0}"
VIDEO_WIDTH="${VIDEO_WIDTH:-1280}"
VIDEO_HEIGHT="${VIDEO_HEIGHT:-720}"

mkdir -p "$OUT_ROOT" /tmp/unitree_rl_mjlab_mplconfig
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/unitree_rl_mjlab_mplconfig}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"

log() {
  printf '[%s] %s\n' "$(date --iso-8601=seconds)" "$*" | tee -a "$OUT_ROOT/watch.log"
}

checkpoint_path() {
  local iteration="$1"
  printf '%s/model_%s.pt' "$RUN_DIR" "$iteration"
}

all_done() {
  local iteration
  for iteration in $ITERATIONS; do
    if [ ! -f "$OUT_ROOT/recovery_model_${iteration}/.done" ]; then
      return 1
    fi
  done
  return 0
}

log "recovery-only watcher started"
log "run_dir=${RUN_DIR}"
log "iterations=${ITERATIONS}"
log "steps=${STEPS} video_steps=${VIDEO_STEPS} num_envs=${NUM_ENVS} device=${DEVICE}"

while true; do
  for iteration in $ITERATIONS; do
    out_dir="$OUT_ROOT/recovery_model_${iteration}"
    done_file="$out_dir/.done"
    running_file="$out_dir/.running"
    checkpoint_file="$(checkpoint_path "$iteration")"

    if [ -f "$done_file" ] || [ -f "$running_file" ]; then
      continue
    fi
    if [ ! -f "$checkpoint_file" ]; then
      continue
    fi

    mkdir -p "$out_dir"
    touch "$running_file"
    log "evaluating recovery-only model_${iteration}: ${checkpoint_file}"
    set +e
    TASK_ID="$TASK_ID" \
      MOTION_FILE="$MOTION_FILE" \
      RUN_DIR="$RUN_DIR" \
      CHECKPOINT_FILE="$checkpoint_file" \
      NUM_ENVS="$NUM_ENVS" \
      STEPS="$STEPS" \
      DEVICE="$DEVICE" \
      OUT_ROOT="$OUT_ROOT" \
      VIDEO="$VIDEO" \
      VIDEO_STEPS="$VIDEO_STEPS" \
      VIDEO_WIDTH="$VIDEO_WIDTH" \
      VIDEO_HEIGHT="$VIDEO_HEIGHT" \
      scripts/verify_l0_v2_recovery_play.sh > "$out_dir/eval.log" 2>&1
    status=$?
    set -e
    rm -f "$running_file"

    if [ "$status" -eq 0 ]; then
      touch "$done_file"
      log "finished recovery-only model_${iteration}"
    else
      log "recovery-only model_${iteration} failed with status=${status}; will retry after poll"
    fi
  done

  if all_done; then
    log "all requested recovery-only evals completed"
    exit 0
  fi

  sleep "$POLL_SEC"
done
