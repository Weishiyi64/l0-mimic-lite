#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../../.." && pwd -P)"
PYTHON_BIN="${MIMIC_LITE_PYTHON:-${REPO_ROOT}/venv/mjlab/.venv/bin/python}"
RUNNER="${SCRIPT_DIR}/run_l0_v2_mimic_lite_onnx_mujoco.py"
DEPLOY_RUNNER="${SCRIPT_DIR}/validate_monolithic_sim2sim.py"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Python environment not found: ${PYTHON_BIN}" >&2
  echo "Set MIMIC_LITE_PYTHON to the Python executable containing MuJoCo and ONNX Runtime." >&2
  exit 1
fi

show_help() {
  cat <<'EOF'
Usage:
  # Native two-input MimicLite policy (existing behavior)
  sim2sim.sh [native] --policy POLICY.onnx --motion MOTION.onnx [options]

  # Deployment-compatible one-input monolithic policy
  sim2sim.sh deploy \
    --policy policy.onnx \
    --config rl_config.yaml \
    --reference-motion native_motion_deploy.onnx \
    [--no-headless] [--realtime] [options]

Modes:
  native   Run the original policy[399] + command[240] ABI (default).
  deploy   Run obs[1,560] -> actions[1,21] exactly as prepared for ROS2 deploy.

The deploy mode uses the native MimicLite 0.005 s physics step and L0 V5 TN
motor torque-speed limits. With --no-randomization it uses deterministic direct
actions; with --randomization it samples the training action delay (1-3 physics
substeps) and smoothing (0.8-1.0). Pass --physics-dt/--action-delay/
--action-alpha/--no-tn-motor for an explicit deployment-side comparison.

Use '<mode> --help' for all runner-specific options.
EOF
}

MODE="native"
if [[ $# -gt 0 ]]; then
  case "$1" in
    deploy|monolithic|--deploy)
      MODE="deploy"
      shift
      ;;
    native)
      shift
      ;;
    -h|--help)
      show_help
      exit 0
      ;;
  esac
fi

if [[ "${MODE}" == "deploy" ]]; then
  exec "${PYTHON_BIN}" "${DEPLOY_RUNNER}" "$@"
fi

exec "${PYTHON_BIN}" "${RUNNER}" "$@"
