#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-/home/shibo/anaconda3/envs/unitree_rl_mjlab/bin/python}"
GPU_ID="${GPU_ID:-0}"
MOTION_FILE="${MOTION_FILE:-src/assets/motions/l0_v2/dance1_subject2_mjlab_aligned_zdown_3cm.npz}"
NUM_ENVS="${NUM_ENVS:-8192}"
STAGE1_RUN="${STAGE1_RUN:-2026-05-02_15-40-19}"
STAGE1_CHECKPOINT="${STAGE1_CHECKPOINT:-model_30000.pt}"
STAMP="$(date +%Y%m%d_%H%M%S)"
STAGE2_RUN_NAME="${STAGE2_RUN_NAME:-hip_dof_fix_stage2_${STAMP}}"
STAGE3_RUN_NAME="${STAGE3_RUN_NAME:-hip_dof_fix_stage3_${STAMP}}"
PIPELINE_LOG_DIR="${PIPELINE_LOG_DIR:-logs/l0_v2_pipeline/hip_dof_fix_continue_${STAMP}}"
PIPELINE_LOG="${PIPELINE_LOG_DIR}/pipeline.log"

mkdir -p "$PIPELINE_LOG_DIR" /tmp/unitree_rl_mjlab_mplconfig

export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/unitree_rl_mjlab_mplconfig}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${GPU_ID}}"

log() {
  printf '[%s] %s\n' "$(date --iso-8601=seconds)" "$*" | tee -a "$PIPELINE_LOG"
}

run_stage() {
  local stage_name="$1"
  local task_id="$2"
  shift 2

  log "Starting ${stage_name}: ${task_id}"
  set +e
  "$PYTHON_BIN" scripts/train.py "$task_id" \
    --motion-file="$MOTION_FILE" \
    --env.scene.num-envs="$NUM_ENVS" \
    --env.commands.motion.sampling-mode=adaptive \
    "$@" 2>&1 | tee -a "${PIPELINE_LOG_DIR}/${stage_name}.log"
  local status=${PIPESTATUS[0]}
  set -e
  log "Finished ${stage_name} with status=${status}"
  return "$status"
}

log "L0-V2 Stage-II/III hip_dof_fix pipeline starting"
log "root=${ROOT}"
log "python=${PYTHON_BIN}"
log "gpu_id=${GPU_ID}"
log "motion_file=${MOTION_FILE}"
log "num_envs=${NUM_ENVS}"
log "stage2_run_name=${STAGE2_RUN_NAME}"
log "stage3_run_name=${STAGE3_RUN_NAME}"
log "log_dir=${PIPELINE_LOG_DIR}"

run_stage "stage2" "L0_V2-Stage-II" \
  --agent.resume=True \
  --agent.load-run="$STAGE1_RUN" \
  --agent.load-checkpoint="$STAGE1_CHECKPOINT" \
  --agent.run-name="$STAGE2_RUN_NAME"

run_stage "stage3" "L0_V2-Stage-III" \
  --agent.resume=True \
  --agent.load-run=".*${STAGE2_RUN_NAME}" \
  --agent.load-checkpoint=model_60000.pt \
  --agent.run-name="$STAGE3_RUN_NAME"

log "L0-V2 Stage-II/III hip_dof_fix pipeline completed"
