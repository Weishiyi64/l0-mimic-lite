#!/usr/bin/env bash
# Reproduce docs/beginner/pretrained-finetune.md using the active_adaption environment.
set -euo pipefail
show_help() {
  cat <<'EOF'
Usage: bash projects/mimic-lite/scripts/train_pretrained_finetune.sh [options]
CLI options override environment variables; otherwise built-in defaults apply.
  --task TASK                 TASK=tracking-act-0003-l0
  --dataset-root PATH         L0_DATASET_ROOT=<repo>/dataset
  --base-pt PATH              BASE_PT=<repo>/checkpoints/base_o47xcbco/checkpoint_10000.pt
  --exp PATH                  EXP=<repo>/projects/mimic-lite/experiments/<date>_<task>_finetune
  --gpu ID                    GPU_ID=0 (one physical GPU index or UUID)
  --seed N                    SEED=42
  --conda-sh PATH              CONDA_SH=/home/luvbot/miniconda3/etc/profile.d/conda.sh
  --conda-env train             CONDA_ENV=active_adaption
  --total-iters N             TOTAL_ITERS=500 (optimizer updates)
  --num-envs N                TRAIN_NUM_ENVS=4096
  --prep-num-envs N           PREP_NUM_ENVS=256
  --capacity-num-envs N       CAPACITY_NUM_ENVS=256
  --checkpoint-interval N     CHECKPOINT_INTERVAL=100
  --early-stop BOOL           EARLY_STOP=false (explicit true enables whole-run stopping)
  --select-best BOOL          SELECT_BEST=false (explicit true publishes the selected actor)
  --control-config PATH       Optional training_control parameter YAML
  --print-config              Print selected settings without activation or launch
  -h, --help                  Show help
Data selection comes from the task YAML; no action-ID lookup is used.
EOF
}
PRINT_CONFIG=false
while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) show_help; exit 0 ;;
    --print-config) PRINT_CONFIG=true; shift; continue ;;
    --task) setting=TASK ;;
    --dataset-root) setting=L0_DATASET_ROOT ;;
    --base-pt) setting=BASE_PT ;;
    --exp) setting=EXP ;;
    --gpu) setting=GPU_ID ;;
    --seed) setting=SEED ;;
    --conda-sh) setting=CONDA_SH ;;
    --conda-env) setting=CONDA_ENV ;;
    --total-iters) setting=TOTAL_ITERS ;;
    --num-envs) setting=TRAIN_NUM_ENVS ;;
    --prep-num-envs) setting=PREP_NUM_ENVS ;;
    --capacity-num-envs) setting=CAPACITY_NUM_ENVS ;;
    --checkpoint-interval) setting=CHECKPOINT_INTERVAL ;;
    --early-stop) setting=EARLY_STOP ;;
    --select-best) setting=SELECT_BEST ;;
    --control-config) setting=CONTROL_CONFIG ;;
    *) echo "Unknown option: $1; use --help." >&2; exit 2 ;;
  esac
  [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || {
    echo "Missing value for $1" >&2; exit 2;
  }
  printf -v "$setting" '%s' "$2"
  export "$setting"
  shift 2
done
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd -P)"
cd "$ROOT"
# Edit these defaults here or override them with environment variables / CLI.
export ROOT TASK="${TASK:-tracking-act-0003-l0}"
export L0_DATASET_ROOT="${L0_DATASET_ROOT:-$ROOT/dataset}"
export BASE_PT="${BASE_PT:-$ROOT/checkpoints/base_o47xcbco/checkpoint_10000.pt}"
RUN_LABEL="${TASK#tracking-}"
RUN_LABEL="${RUN_LABEL%-l0}"
export EXP="${EXP:-$ROOT/projects/mimic-lite/experiments/$(date +%Y%m%d)_${RUN_LABEL^^}_finetune}"
export SEED="${SEED:-42}" GPU_ID="${GPU_ID:-0}"
export CFG="$EXP/configs"
[[ "$EXP" == /* && "$L0_DATASET_ROOT" == /* && "$BASE_PT" == /* ]] || {
  echo 'EXP, L0_DATASET_ROOT and BASE_PT must be absolute paths.' >&2; exit 2;
}
[[ "$TASK" == tracking-act-* && "$TASK" != */* && -f "$ROOT/projects/mimic-lite/cfg/task/$TASK.yaml" ]] || {
  echo "Expected an existing tracking-act-* task YAML: $TASK" >&2; exit 2;
}
[[ "$SEED" =~ ^[0-9]+$ ]] || { echo 'SEED must be a nonnegative integer.' >&2; exit 2; }
export PREP_NUM_ENVS="${PREP_NUM_ENVS:-256}"
export CAPACITY_NUM_ENVS="${CAPACITY_NUM_ENVS:-256}"
export TRAIN_NUM_ENVS="${TRAIN_NUM_ENVS:-4096}" TOTAL_ITERS="${TOTAL_ITERS:-500}"
export CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-100}"
export EARLY_STOP="${EARLY_STOP:-false}" SELECT_BEST="${SELECT_BEST:-false}"
export CONTROL_CONFIG="${CONTROL_CONFIG:-}"
for setting in EARLY_STOP SELECT_BEST; do
  [[ "${!setting}" == true || "${!setting}" == false ]] || {
    echo "$setting must be true or false." >&2; exit 2;
  }
done
if [[ -n "$CONTROL_CONFIG" ]]; then
  [[ "$CONTROL_CONFIG" == /* && -s "$CONTROL_CONFIG" ]] || {
    echo 'CONTROL_CONFIG must be an existing absolute YAML path.' >&2; exit 2;
  }
fi
for setting in PREP_NUM_ENVS CAPACITY_NUM_ENVS TRAIN_NUM_ENVS TOTAL_ITERS CHECKPOINT_INTERVAL; do
  [[ "${!setting}" =~ ^[1-9][0-9]*$ ]] || { echo "$setting must be a positive integer." >&2; exit 2; }
done
if "$PRINT_CONFIG"; then
  for setting in TASK L0_DATASET_ROOT BASE_PT EXP GPU_ID SEED PREP_NUM_ENVS CAPACITY_NUM_ENVS TRAIN_NUM_ENVS TOTAL_ITERS CHECKPOINT_INTERVAL EARLY_STOP SELECT_BEST CONTROL_CONFIG; do
    printf '%s=%q\n' "$setting" "${!setting}"
  done
  exit 0
fi
export MODEL="$ROOT/projects/mimic-lite/mimic_lite/assets/l0_v2/xmls/l0_v2.xml"
export SIM_MODEL="$ROOT/projects/mimic-lite/mimic_lite/assets/l0_v2/xmls/l0_v2_sim2sim.xml"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 MIMIC_LITE_LOCAL_ASSETS_ONLY=1
export MUJOCO_GL=egl
export CUDA_VISIBLE_DEVICES="$GPU_ID"
# Conda activation scripts may reference unset variables.
set +u
source "${CONDA_SH:-/home/luvbot/miniconda3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-active_adaption}"
set -u
test -s "$(readlink -f "$(command -v python)")"
python --version
python - <<'PYTHON'
import sys, torch, mujoco, mjlab, warp, hydra, tensorboard, onnx, onnxruntime
print('Python:', sys.executable)
print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available())
print('MuJoCo:', mujoco.__version__)
assert torch.cuda.is_available(), 'MJLab requires CUDA'
PYTHON
aa-discover-projects
aa-project enable mimic_lite

check_gpu() {
  nvidia-smi
  local gpu_uuid active_jobs
  gpu_uuid=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid --format=csv,noheader)
  [[ "$gpu_uuid" == GPU-* && "$gpu_uuid" != *$'\n'* ]] || {
    echo 'GPU_ID must select one physical GPU.' >&2; return 1;
  }
  active_jobs=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader)
  if [[ "$active_jobs" == *"$gpu_uuid"* ]]; then
    echo "GPU $CUDA_VISIBLE_DEVICES has an active compute job; launch stopped." >&2
    return 1
  fi
}

check_checkpoint() {
  python - "$1" <<'PYTHON'
import sys, torch
from collections.abc import Mapping
state = torch.load(sys.argv[1], map_location='cpu', weights_only=False)
assert 'policy' in state and 'cfg' in state
count = 0
def check(value):
    global count
    if isinstance(value, torch.Tensor):
        count += 1
        assert torch.isfinite(value).all(), 'checkpoint contains NaN/Inf'
    elif isinstance(value, Mapping):
        for v in value.values(): check(v)
    elif isinstance(value, (list, tuple)):
        for v in value: check(v)
check(state['policy'])
assert count > 0
print('FINITE_CHECKPOINT_PASS', sys.argv[1], count)
PYTHON
}

for run in configs smoke capacity train; do
  [[ ! -e "$EXP/$run" ]] || { echo "Existing $EXP/$run; use a new EXP." >&2; exit 1; }
done
test -s "$BASE_PT"
test -s "$MODEL"
mkdir -p "$EXP/records" "$EXP/videos" "$EXP/onnx"
git rev-parse HEAD > "$EXP/records/source_commit.txt"
git status --short > "$EXP/records/source_status.txt"
python -m pip freeze > "$EXP/records/python_packages.txt"


python projects/mimic-lite/scripts/train.py \
  task="$TASK" backend=mjlab --cfg job --resolve \
  > "$EXP/records/task_preview.yaml"

preparation_options=()
if [[ -n "$CONTROL_CONFIG" ]]; then
  preparation_options+=(--control-config "$CONTROL_CONFIG")
fi
python projects/mimic-lite/scripts/prepare_l0_motion_finetune.py \
  --task "$TASK" --checkpoint "$BASE_PT" \
  --dataset-root "$L0_DATASET_ROOT" --output-dir "$EXP" \
  --num-envs "$PREP_NUM_ENVS" --total-iters "$TOTAL_ITERS" "${preparation_options[@]}"

# Use the actual selected task data rather than reconstructing an action path.
export MOTION_NPZ
MOTION_NPZ=$(python - "$CFG/preparation.json" <<'PYTHON'
import json, sys
print(json.load(open(sys.argv[1]))['motion'])
PYTHON
)
sha256sum "$BASE_PT" "$MOTION_NPZ" > "$EXP/records/source_sha256.txt"
python - "$CFG/task_resolved.yaml" <<'PYTHON' >> "$EXP/records/source_sha256.txt"
import hashlib, sys
from pathlib import Path
from omegaconf import OmegaConf
cfg = OmegaConf.load(sys.argv[1])
for motion in cfg.command.motion_cfgs.values():
    path = Path(motion.path) / 'manifest.json'
    print(hashlib.sha256(path.read_bytes()).hexdigest(), path)
PYTHON

python projects/mimic-lite/scripts/train.py \
  --config-path "$CFG" --config-name finetune --cfg job --resolve \
  > "$EXP/records/finetune_resolved.yaml"

check_gpu
python projects/mimic-lite/scripts/train.py \
  --config-path "$CFG" --config-name finetune \
  seed="$SEED" task.num_envs=16 total_iters=2 checkpoint_interval=2 upload_interval=2 \
  wandb.mode=disabled hydra.run.dir="$EXP/smoke" \
  2>&1 | tee "$EXP/records/smoke.log"


check_checkpoint "$EXP/smoke/checkpoint_latest.pt"
check_gpu
python projects/mimic-lite/scripts/train.py \
  --config-path "$CFG" --config-name finetune \
  seed="$SEED" task.num_envs="$CAPACITY_NUM_ENVS" total_iters=2 checkpoint_interval=2 upload_interval=2 \
  wandb.mode=disabled hydra.run.dir="$EXP/capacity" \
  2>&1 | tee "$EXP/records/capacity.log"

check_checkpoint "$EXP/capacity/checkpoint_latest.pt"
check_gpu
python projects/mimic-lite/scripts/train.py \
  --config-path "$CFG" --config-name finetune \
  seed="$SEED" task.num_envs="$TRAIN_NUM_ENVS" total_iters="$TOTAL_ITERS" checkpoint_interval="$CHECKPOINT_INTERVAL" upload_interval="$CHECKPOINT_INTERVAL" wandb.mode=offline \
  training_control.early_stop="$EARLY_STOP" training_control.select_best="$SELECT_BEST" \
  hydra.run.dir="$EXP/train" \
  2>&1 | tee "$EXP/records/train.log"

export TUNED_PT="$EXP/train/checkpoint_latest.pt"
test -s "$TUNED_PT"
readlink -f "$TUNED_PT"

check_checkpoint "$TUNED_PT"
printf "Training complete: %s\n" "$EXP"
