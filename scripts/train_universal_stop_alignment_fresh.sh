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
  --stationary-reward-recipe contact6-universal-stop-align-w10 \
  --turn-stop-training-recipe high-risk-universal-stop-touchdown \
  --amp-data-recipe dual-base-turn \
  --env.scene.num-envs 4096 \
  --agent.seed 42 \
  --agent.resume False \
  --agent.max-iterations 10000 \
  --agent.amp-num-preload-transitions 2000000 \
  --agent.run-name universal_stop_align_10k_fresh_20261116
