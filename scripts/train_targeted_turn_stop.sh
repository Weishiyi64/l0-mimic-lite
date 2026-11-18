#!/usr/bin/env bash
set -euo pipefail
cd /workspace/LeggedLab_AMP_mjlab

python_runner=/workspace/isaaclab/isaaclab.sh
run_name=dual_contact6_bodyyaw_only_w10_highrisk_phase_touchdown_20261112_fresh
log_file=logs/train_highrisk_phase_touchdown_fresh_20261112.log
exit_file=logs/train_highrisk_phase_touchdown_fresh_20261112.exit

set +e
"$python_runner" -p -u scripts/train.py l0_flat_amp \
  --stationary-reward-recipe contact6-body-yaw-only-w10 \
  --turn-stop-training-recipe high-risk-phase-touchdown \
  --amp-data-recipe dual-base-turn \
  --env.scene.num-envs 4096 \
  --agent.seed 42 \
  --agent.resume False \
  --agent.max-iterations 10000 \
  --agent.amp-num-preload-transitions 2000000 \
  --agent.run-name "$run_name" \
  > "$log_file" 2>&1
status=$?
set -e
printf '%s\n' "$status" > "$exit_file"
exit "$status"
