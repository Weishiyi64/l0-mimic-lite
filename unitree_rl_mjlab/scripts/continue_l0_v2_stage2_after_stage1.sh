#!/usr/bin/env bash
set -euo pipefail

source /home/luvbot/miniconda3/etc/profile.d/conda.sh
conda activate unitree_rl_mjlab

STAGE1_PID="${STAGE1_PID:-1768023}"
STAGE1_RUN="${STAGE1_RUN:-logs/rsl_rl/l0_v2_tracking/2026-05-15_16-17-29}"
MOTION_FILE="${MOTION_FILE:-src/assets/motions/l0_v2/dance1_subject2_feet_ground_best_mjlab_footlock_smooth.npz}"
NUM_ENVS="${NUM_ENVS:-8192}"
MAX_ITERATIONS="${MAX_ITERATIONS:-30001}"
POLL_SECONDS="${POLL_SECONDS:-60}"

mkdir -p logs/manual_launch
STAGE2_LOG="${STAGE2_LOG:-logs/manual_launch/l0_v2_stage2_soft_curriculum_no_hard_$(date +%Y%m%d_%H%M%S).log}"
CHECKPOINT="${STAGE1_RUN}/model_30000.pt"

echo "[INFO] $(date +'%F %T') waiting for Stage I pid=${STAGE1_PID}"
while kill -0 "${STAGE1_PID}" 2>/dev/null; do
  sleep "${POLL_SECONDS}"
done

echo "[INFO] $(date +'%F %T') Stage I process exited; waiting for ${CHECKPOINT}"
for _ in $(seq 1 60); do
  if [[ -f "${CHECKPOINT}" ]]; then
    break
  fi
  sleep "${POLL_SECONDS}"
done

if [[ ! -f "${CHECKPOINT}" ]]; then
  echo "[ERROR] $(date +'%F %T') missing expected checkpoint: ${CHECKPOINT}" >&2
  exit 1
fi

echo "[INFO] $(date +'%F %T') starting Stage II from ${CHECKPOINT}"
echo "[INFO] Stage II log: ${STAGE2_LOG}"

python scripts/train.py L0_V2-Stage-II-wo_estimation \
  --motion-file="${MOTION_FILE}" \
  --env.scene.num-envs="${NUM_ENVS}" \
  --env.commands.motion.sampling-mode=adaptive \
  --agent.logger=tensorboard \
  --agent.max-iterations="${MAX_ITERATIONS}" \
  --agent.resume=True \
  --agent.load-run="$(basename "${STAGE1_RUN}")" \
  --agent.load-checkpoint=model_30000.pt \
  > "${STAGE2_LOG}" 2>&1

echo "[INFO] $(date +'%F %T') Stage II finished"
