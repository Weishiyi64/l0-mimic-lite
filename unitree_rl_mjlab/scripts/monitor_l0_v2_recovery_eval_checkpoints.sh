#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

RUN_DIR="${RUN_DIR:?RUN_DIR is required}"
TASK_ID="${TASK_ID:-L0_V2-Stage-I-wo_estimation}"
MOTION_FILE="${MOTION_FILE:-src/assets/motions/l0_v2/dance1_subject2_feet_ground_best_mjlab_footlock_smooth.npz}"
NUM_ENVS="${NUM_ENVS:-64}"
STEPS="${STEPS:-500}"
CHECKPOINT_ITERS="${CHECKPOINT_ITERS:-5000 10000 15000 20000 25000 30000}"
OUT_PREFIX="${OUT_PREFIX:-stage1_2xvel}"
POLL_SECONDS="${POLL_SECONDS:-120}"
NVIDIA_580126="${NVIDIA_580126:-/home/luvbot/.cache/nvidia-580.126.09/NVIDIA-Linux-x86_64-580.126.09}"

if [ -d "$NVIDIA_580126" ]; then
  export LD_LIBRARY_PATH="${NVIDIA_580126}:${LD_LIBRARY_PATH:-}"
fi

timestamp() {
  date +"%Y-%m-%d %H:%M:%S"
}

summary_line() {
  local iter="$1"
  local out_dir="$2"
  /home/luvbot/miniconda3/envs/unitree_rl_mjlab/bin/python - "$iter" "$out_dir" <<'PY'
import json
import sys
from pathlib import Path

iteration = sys.argv[1]
out_dir = Path(sys.argv[2])
summary = json.loads((out_dir / "summary.json").read_text())
print(
  "CHECKPOINT_SUMMARY "
  f"iter={iteration} "
  f"ever_standing={summary['ever_standing_success_pct']} "
  f"final_standing={summary['final_standing_success_pct']} "
  f"final_height={summary['final_height_ratio_mean']} "
  f"ever_roll={summary['ever_roll_success_pct']} "
  f"vel_over={summary['actual_joint_vel_over_limit_pct']} "
  f"target_over={summary['target_rate_over_limit_pct']} "
  f"summary={out_dir / 'summary.json'}"
)
PY
}

for iter in $CHECKPOINT_ITERS; do
  if [ "$iter" = "30000" ]; then
    checkpoint="${RUN_DIR}/model_29999.pt"
  else
    checkpoint="${RUN_DIR}/model_${iter}.pt"
  fi

  echo "[$(timestamp)] waiting checkpoint ${checkpoint}"
  while [ ! -f "$checkpoint" ]; do
    sleep "$POLL_SECONDS"
  done

  sleep 20
  out_dir="logs/l0_v2_policy_eval/${OUT_PREFIX}_model_${iter}_recovery_$(date +%Y%m%d_%H%M%S)"
  echo "[$(timestamp)] eval start iter=${iter} checkpoint=${checkpoint} out_dir=${out_dir}"
  /home/luvbot/miniconda3/envs/unitree_rl_mjlab/bin/python scripts/eval_l0_v2_policy.py \
    --task-id "$TASK_ID" \
    --checkpoint-file "$checkpoint" \
    --motion-file "$MOTION_FILE" \
    --mode recovery \
    --num-envs "$NUM_ENVS" \
    --steps "$STEPS" \
    --out-dir "$out_dir"
  echo "[$(timestamp)] eval done iter=${iter}"
  summary_line "$iter" "$out_dir"
done

echo "[$(timestamp)] monitor done"
