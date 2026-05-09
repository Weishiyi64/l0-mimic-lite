#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

POLICY_ONNX="${POLICY_ONNX:-logs/rsl_rl/g1_tracking/2026-05-02_02-16-29/policy.onnx}"
POLICY_DATA="${POLICY_DATA:-}"
SIM_BIN="${SIM_BIN:-simulate/build/unitree_mujoco}"
G1_CTRL_BIN="${G1_CTRL_BIN:-deploy/robots/g1/build/g1_ctrl}"
NETWORK="${NETWORK:-lo}"
SIM_DELAY_SEC="${SIM_DELAY_SEC:-2}"

# Override this if your local Unitree deploy tree expects another policy path.
DEPLOY_POLICY_DIR="${DEPLOY_POLICY_DIR:-deploy/robots/g1/config/policy/motion/1307/exported}"

if [ ! -f "$POLICY_ONNX" ]; then
  echo "Policy ONNX not found: $POLICY_ONNX" >&2
  exit 1
fi

if [ ! -x "$SIM_BIN" ]; then
  cat >&2 <<EOF
Simulator binary not found or not executable: $SIM_BIN

This checkout contains the mjlab training/play code, but it does not currently
contain the Unitree sim2sim deployment tree under:
  simulate/
  deploy/

Set SIM_BIN and G1_CTRL_BIN to your local Unitree RL Mjlab sim2sim build, or copy
the official deploy/simulate folders into this checkout and build them first.
EOF
  exit 1
fi

if [ ! -x "$G1_CTRL_BIN" ]; then
  cat >&2 <<EOF
G1 controller binary not found or not executable: $G1_CTRL_BIN

Build the Unitree G1 deploy controller first, or set G1_CTRL_BIN to the existing
controller binary in your local Unitree RL Mjlab deployment checkout.
EOF
  exit 1
fi

mkdir -p "$DEPLOY_POLICY_DIR"
cp -f "$POLICY_ONNX" "$DEPLOY_POLICY_DIR/policy.onnx"
if [ -n "$POLICY_DATA" ]; then
  if [ ! -f "$POLICY_DATA" ]; then
    echo "Policy ONNX external data not found: $POLICY_DATA" >&2
    exit 1
  fi
  cp -f "$POLICY_DATA" "$DEPLOY_POLICY_DIR/policy.onnx.data"
fi

echo "Copied policy to: $DEPLOY_POLICY_DIR"
echo "Starting simulator: $SIM_BIN"
"$SIM_BIN" &
sim_pid=$!

cleanup() {
  if kill -0 "$sim_pid" 2>/dev/null; then
    kill "$sim_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT

sleep "$SIM_DELAY_SEC"

echo "Starting G1 controller: $G1_CTRL_BIN --network=$NETWORK"
exec "$G1_CTRL_BIN" --network="$NETWORK" "$@"
