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

"${python_command[@]}" -u scripts/train.py l0_flat_amp \
  --stationary-reward-recipe contact6-stop-align-stable-w10 \
  --hip-roll-yaw-kd 1.0 \
  --turn-stop-training-recipe high-risk-phase-touchdown \
  --amp-data-recipe dual-base-turn \
  --env.scene.num-envs 4096 \
  --agent.seed 42 \
  --agent.resume False \
  --agent.max-iterations 10000 \
  --agent.amp-num-preload-transitions 2000000 \
  --agent.run-name stop_align_stable_kd1_10k_fresh_20261113
