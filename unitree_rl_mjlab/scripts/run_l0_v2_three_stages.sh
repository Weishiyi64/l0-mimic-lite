#!/usr/bin/env bash
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1

PYTHON_BIN="${PYTHON_BIN:-/home/shibo/anaconda3/envs/unitree_rl_mjlab/bin/python}"
GPU_ID="${GPU_ID:-0}"
GPU_WAIT_THRESHOLD_MB="${GPU_WAIT_THRESHOLD_MB:-2500}"
GPU_WAIT_INTERVAL_SEC="${GPU_WAIT_INTERVAL_SEC:-60}"
MOTION_FILE="${MOTION_FILE:-src/assets/motions/l0_v2/dance1_subject2_mjlab_aligned_zdown_3cm.npz}"
NUM_ENVS="${NUM_ENVS:-8192}"
STAMP="$(date +%Y%m%d_%H%M%S)"
PIPELINE_LOG_DIR="${PIPELINE_LOG_DIR:-logs/l0_v2_pipeline/${STAMP}}"
LOCK_DIR="${ROOT}/logs/l0_v2_pipeline.lock"

mkdir -p "$PIPELINE_LOG_DIR" /tmp/unitree_rl_mjlab_mplconfig
PIPELINE_LOG="${PIPELINE_LOG_DIR}/pipeline.log"

if ! mkdir "$LOCK_DIR" 2>/dev/null; then
  echo "Another G1 1307 pipeline appears to be running: $LOCK_DIR"
  exit 2
fi
trap 'rm -rf "$LOCK_DIR"' EXIT

log() {
  echo "$*" | tee -a "$PIPELINE_LOG"
}

export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/unitree_rl_mjlab_mplconfig}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${GPU_ID}}"

log "[$(date --iso-8601=seconds)] L0-V2 three-stage pipeline starting"
log "root=${ROOT}"
log "python=${PYTHON_BIN}"
log "gpu_id=${GPU_ID}"
log "motion_file=${MOTION_FILE}"
log "num_envs=${NUM_ENVS}"
log "log_dir=${PIPELINE_LOG_DIR}"

wait_for_gpu() {
  while true; do
    local used compute_count
    used="$(nvidia-smi -i "$GPU_ID" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')"
    compute_count="$(nvidia-smi -i "$GPU_ID" --query-compute-apps=pid --format=csv,noheader | awk 'NF { count++ } END { print count + 0 }')"

    if [[ "$used" =~ ^[0-9]+$ ]] && [ "$used" -le "$GPU_WAIT_THRESHOLD_MB" ] && [ "$compute_count" -eq 0 ]; then
      log "[$(date --iso-8601=seconds)] GPU ${GPU_ID} is available: memory_used=${used}MiB compute_processes=${compute_count}"
      break
    fi

    log "[$(date --iso-8601=seconds)] Waiting for GPU ${GPU_ID}: memory_used=${used}MiB compute_processes=${compute_count}, threshold=${GPU_WAIT_THRESHOLD_MB}MiB"
    sleep "$GPU_WAIT_INTERVAL_SEC"
  done
}

run_stage() {
  local stage_name="$1"
  local task_id="$2"
  shift 2

  log "[$(date --iso-8601=seconds)] Starting ${stage_name}: ${task_id}"
  "$PYTHON_BIN" scripts/train.py "$task_id" \
    --motion_file="$MOTION_FILE" \
    --env.scene.num-envs="$NUM_ENVS" \
    --env.commands.motion.sampling-mode=adaptive \
    "$@" 2>&1 | tee -a "${PIPELINE_LOG_DIR}/${stage_name}.log"

  local status=${PIPESTATUS[0]}
  log "[$(date --iso-8601=seconds)] Finished ${stage_name} with status=${status}"
  return "$status"
}

wait_for_gpu

EXPERIMENT_LOG_ROOT="${EXPERIMENT_LOG_ROOT:-logs/rsl_rl/l0_v2_tracking}"
STAGE3_MAX_ITERATIONS="${STAGE3_MAX_ITERATIONS:-10000}"

find_latest_checkpoint() {
  find "$EXPERIMENT_LOG_ROOT" -maxdepth 2 -name 'model_*.pt' -printf '%T@ %p\n' \
    | sort -nr \
    | awk 'NR==1 { sub(/^[^ ]+ /, ""); print }'
}

run_stage "stage1" "L0_V2-Stage-I" || exit $?
run_stage "stage2" "L0_V2-Stage-II" --agent.resume=True || exit $?

STAGE2_CHECKPOINT="$(find_latest_checkpoint)"
if [ -z "${STAGE2_CHECKPOINT}" ] || [ ! -f "${STAGE2_CHECKPOINT}" ]; then
  log "[$(date --iso-8601=seconds)] Failed to locate stage 2 checkpoint under ${EXPERIMENT_LOG_ROOT}"
  exit 3
fi
log "[$(date --iso-8601=seconds)] Using stage 2 teacher checkpoint: ${STAGE2_CHECKPOINT}"

run_stage "stage3_distill" "L0_V2-Stage-III-Distill" \
  --teacher-checkpoint="${STAGE2_CHECKPOINT}" \
  --agent.max-iterations="${STAGE3_MAX_ITERATIONS}" || exit $?

log "[$(date --iso-8601=seconds)] L0-V2 three-stage pipeline completed"
