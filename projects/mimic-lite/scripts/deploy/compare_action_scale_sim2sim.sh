#!/usr/bin/env bash
set -euo pipefail

show_help() {
  cat <<'EOF'
Compare the former hard-coded Holosoma action scale with the action scale
stored in a MimicLite policy export YAML.

Usage:
  compare_action_scale_sim2sim.sh POLICY.onnx POLICY.yaml MOTION.onnx OUTPUT_DIR

The monolithic policy is built once. Both deterministic MuJoCo runs use the
same policy, motion, seed, timing, TN motor model, and initial state; only the
action_scale in rl_config.yaml differs.
EOF
}

if [[ $# -ne 4 ]]; then
  show_help >&2
  exit 2
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
RUNTIME_DEPLOY_DIR="${MIMIC_LITE_DEPLOY_DIR:-${SCRIPT_DIR}}"
REPO_ROOT="$(cd -- "${RUNTIME_DEPLOY_DIR}/../../../.." && pwd -P)"
PYTHON_BIN="${MIMIC_LITE_PYTHON:-${REPO_ROOT}/venv/mjlab/.venv/bin/python}"
POLICY_SOURCE="$(realpath -- "$1")"
POLICY_CONFIG="$(realpath -- "$2")"
MOTION_SOURCE="$(realpath -- "$3")"
OUTPUT_DIR="$(realpath -m -- "$4")"

for path in "${POLICY_SOURCE}" "${POLICY_CONFIG}" "${MOTION_SOURCE}"; do
  if [[ ! -f "${path}" ]]; then
    echo "Required input not found: ${path}" >&2
    exit 1
  fi
done
if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Python environment not found: ${PYTHON_BIN}" >&2
  exit 1
fi

mkdir -p -- "${OUTPUT_DIR}/bundle" "${OUTPUT_DIR}/records" "${OUTPUT_DIR}/videos"

"${PYTHON_BIN}" "${RUNTIME_DEPLOY_DIR}/prepare_robot_deploy_onnx.py" \
  --policy "${POLICY_SOURCE}" \
  --motion "${MOTION_SOURCE}" \
  --policy-output "${OUTPUT_DIR}/bundle/native_policy_deploy.onnx" \
  --motion-output "${OUTPUT_DIR}/bundle/native_motion_deploy.onnx" \
  --opset 18

"${PYTHON_BIN}" "${SCRIPT_DIR}/build_monolithic_robot_policy.py" \
  --policy "${OUTPUT_DIR}/bundle/native_policy_deploy.onnx" \
  --policy-config "${POLICY_CONFIG}" \
  --motion "${OUTPUT_DIR}/bundle/native_motion_deploy.onnx" \
  --policy-output "${OUTPUT_DIR}/bundle/policy.onnx" \
  --motion-output "${OUTPUT_DIR}/bundle/motion.onnx" \
  --config-output "${OUTPUT_DIR}/bundle/rl_config_exported_scale.yaml"

"${PYTHON_BIN}" - \
  "${OUTPUT_DIR}/bundle/rl_config_exported_scale.yaml" \
  "${OUTPUT_DIR}/bundle/rl_config_old_hardcoded_scale.yaml" \
  "${OUTPUT_DIR}/records/action_scale_comparison.csv" <<'PY'
from __future__ import annotations

import csv
import sys
from pathlib import Path

import yaml

new_path = Path(sys.argv[1])
old_path = Path(sys.argv[2])
csv_path = Path(sys.argv[3])

old_hardcoded_scale = [
    0.7599, 0.5699, 0.2639, 0.7599, 0.2852, 0.5506,
    0.7599, 0.5699, 0.2639, 0.7599, 0.2852, 0.5506,
    1.9902, 1.9902, 1.9902, 1.9902, 1.9902, 1.9902,
    0.5506, 0.5506, 0.5506,
]

new_config = yaml.safe_load(new_path.read_text(encoding="utf-8"))
old_config = yaml.safe_load(new_path.read_text(encoding="utf-8"))
joint_names = new_config["RobotCfg"]["joint_order_isaac"]
new_scale = new_config["RobotCfg"]["action_scale"]
if len(joint_names) != 21 or len(new_scale) != 21:
    raise RuntimeError("Expected 21 policy joints and action scales")
old_config["RobotCfg"]["action_scale"] = old_hardcoded_scale
old_path.write_text(yaml.safe_dump(old_config, sort_keys=False), encoding="utf-8")

with csv_path.open("w", newline="", encoding="utf-8") as stream:
    writer = csv.writer(stream)
    writer.writerow(
        ["joint", "old_hardcoded_scale", "exported_training_scale", "new_over_old"]
    )
    for joint, old, new in zip(joint_names, old_hardcoded_scale, new_scale, strict=True):
        writer.writerow([joint, old, new, new / old])
PY

DURATION=$("${PYTHON_BIN}" - "${OUTPUT_DIR}/bundle/native_motion_deploy.onnx" <<'PY'
from pathlib import Path
import sys

import onnx

metadata = {
    item.key: item.value
    for item in onnx.load(str(Path(sys.argv[1]))).metadata_props
}
print(f"{int(metadata['num_frames']) / float(metadata['fps']):.2f}")
PY
)

run_case() {
  local name="$1"
  local config="$2"
  "${PYTHON_BIN}" "${RUNTIME_DEPLOY_DIR}/validate_monolithic_sim2sim.py" \
    --policy "${OUTPUT_DIR}/bundle/policy.onnx" \
    --config "${config}" \
    --reference-motion "${OUTPUT_DIR}/bundle/native_motion_deploy.onnx" \
    --duration "${DURATION}" \
    --physics-dt 0.005 \
    --action-delay 0 \
    --action-alpha 1.0 \
    --tn-motor \
    --seed 42 \
    --no-randomization \
    --headless \
    --no-realtime \
    --record \
    --record-path "${OUTPUT_DIR}/videos/${name}.mp4" \
    --record-width 1280 \
    --record-height 720 \
    | tee "${OUTPUT_DIR}/records/${name}.log"
}

run_case old_hardcoded_scale "${OUTPUT_DIR}/bundle/rl_config_old_hardcoded_scale.yaml"
run_case exported_training_scale "${OUTPUT_DIR}/bundle/rl_config_exported_scale.yaml"

"${PYTHON_BIN}" - \
  "${OUTPUT_DIR}/records/old_hardcoded_scale.log" \
  "${OUTPUT_DIR}/records/exported_training_scale.log" \
  "${OUTPUT_DIR}/records/sim2sim_metric_comparison.csv" <<'PY'
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path


def read_metrics(path: Path) -> dict[str, float]:
    metrics = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        key, separator, raw_value = raw_line.partition("=")
        if not separator or " " in key:
            continue
        try:
            value = float(raw_value)
        except ValueError:
            continue
        if math.isfinite(value):
            metrics[key] = value
    return metrics


old = read_metrics(Path(sys.argv[1]))
new = read_metrics(Path(sys.argv[2]))
output = Path(sys.argv[3])
common = sorted(set(old) & set(new))
with output.open("w", newline="", encoding="utf-8") as stream:
    writer = csv.writer(stream)
    writer.writerow(["metric", "old_hardcoded", "exported_training", "delta", "delta_percent"])
    for key in common:
        delta = new[key] - old[key]
        percent = delta / old[key] * 100.0 if old[key] != 0.0 else ""
        writer.writerow([key, old[key], new[key], delta, percent])

priority = [
    "upper_joint_tracking_rmse",
    "upper_joint_tracking_mae",
    "hand_endpoint_position_rmse_m",
    "hand_endpoint_orientation_rmse_deg",
    "head_orientation_rmse_deg",
    "lower_joint_tracking_rmse",
    "root_position_rmse_m",
    "max_abs_action",
]
print("metric,old_hardcoded,exported_training,delta_percent")
for key in priority:
    if key not in old or key not in new:
        continue
    percent = (new[key] - old[key]) / old[key] * 100.0 if old[key] else math.nan
    print(f"{key},{old[key]:.8g},{new[key]:.8g},{percent:.4f}")
PY

if command -v ffmpeg >/dev/null 2>&1; then
  ffmpeg -y \
    -i "${OUTPUT_DIR}/videos/old_hardcoded_scale.mp4" \
    -i "${OUTPUT_DIR}/videos/exported_training_scale.mp4" \
    -filter_complex "[0:v][1:v]hstack=inputs=2[v]" \
    -map "[v]" -an \
    "${OUTPUT_DIR}/videos/action_scale_side_by_side.mp4" \
    > "${OUTPUT_DIR}/records/ffmpeg.log" 2>&1
fi

echo "ACTION_SCALE_AB_DONE"
echo "output=${OUTPUT_DIR}"
