#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-/home/shibo/anaconda3/envs/unitree_rl_mjlab/bin/python}"
RUN_DIR="${RUN_DIR:-logs/rsl_rl/l0_v2_tracking/2026-05-13_19-47-28_stage3_distill_feet_ground}"
MODE="${MODE:-bundled}"
MOTION_FILE="${MOTION_FILE:-src/assets/motions/l0_v2/dance1_subject2_feet_ground_best_mjlab_footlock_smooth.npz}"

if [ ! -d "$RUN_DIR" ]; then
  echo "Run dir not found: $RUN_DIR" >&2
  exit 1
fi

case "$MODE" in
  bundled)
    cmd=("$PYTHON_BIN" scripts/sim2sim_l0_v2.py --run-dir "$RUN_DIR")
    ;;
  actor)
    cmd=(
      "$PYTHON_BIN" scripts/sim2sim_l0_v2_actor.py
      --run-dir "$RUN_DIR"
      --motion-file "$MOTION_FILE"
    )
    ;;
  *)
    echo "Unsupported MODE=$MODE. Use MODE=bundled or MODE=actor." >&2
    exit 1
    ;;
esac

cmd+=("$@")

printf 'Running:'
printf ' %q' "${cmd[@]}"
printf '\n'
exec "${cmd[@]}"
