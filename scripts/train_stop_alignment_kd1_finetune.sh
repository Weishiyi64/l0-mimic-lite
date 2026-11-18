#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

if [[ -n "${PYTHON:-}" ]]; then
  python_command=("$PYTHON")
elif [[ -x /workspace/isaaclab/isaaclab.sh ]]; then
  python_command=(/workspace/isaaclab/isaaclab.sh -p)
else
  python_runner=/home/luvbot/miniconda3/envs/mjlab/bin/python
  python_env_root="$(cd "$(dirname "$python_runner")/.." && pwd)"
  export LD_LIBRARY_PATH="${python_env_root}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  python_command=("$python_runner")
fi

source_run="2026-11-12_12-34-27_dual_contact6_bodyyaw_only_w10_highrisk_phase_touchdown_20261112_fresh"
source_checkpoint="model_10000.pt"

"${python_command[@]}" -u scripts/train.py l0_flat_amp \
  --stationary-reward-recipe contact6-stop-align-stable-w10 \
  --hip-roll-yaw-kd 1.0 \
  --turn-stop-training-recipe high-risk-phase-touchdown \
  --amp-data-recipe dual-base-turn \
  --env.scene.num-envs 4096 \
  --agent.seed 42 \
  --agent.resume True \
  --agent.load-run "$source_run" \
  --agent.load-checkpoint "$source_checkpoint" \
  --agent.max-iterations 1500 \
  --agent.amp-num-preload-transitions 2000000 \
  --agent.run-name model10000_stop_align_stable_kd1_finetune_20261113
