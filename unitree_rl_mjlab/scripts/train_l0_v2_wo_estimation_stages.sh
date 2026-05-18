#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

MOTION_FILE="${MOTION_FILE:-src/assets/motions/l0_v2/dance1_subject2_feet_ground_best_mjlab_footlock_smooth.npz}"
NUM_ENVS="${NUM_ENVS:-8192}"
SAMPLING_MODE="${SAMPLING_MODE:-adaptive}"

COMMON_ARGS=(
  "--motion-file=${MOTION_FILE}"
  "--env.scene.num-envs=${NUM_ENVS}"
  "--env.commands.motion.sampling-mode=${SAMPLING_MODE}"
  "--agent.logger=tensorboard"
)

python scripts/train.py L0_V2-Stage-I-wo_estimation "${COMMON_ARGS[@]}" "$@"
python scripts/train.py L0_V2-Stage-II-wo_estimation "${COMMON_ARGS[@]}" --agent.resume=True "$@"
python scripts/train.py L0_V2-Stage-III-wo_estimation "${COMMON_ARGS[@]}" --agent.resume=True "$@"
