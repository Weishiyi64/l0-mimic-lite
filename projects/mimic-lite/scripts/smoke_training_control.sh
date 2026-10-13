#!/usr/bin/env bash
# Preparation + 16-env/two-update smoke. Both optional controls default OFF.
set -euo pipefail

show_help() {
  cat <<'EOF'
Usage: bash projects/mimic-lite/scripts/smoke_training_control.sh [options]
  --task TASK             Default: tracking-act-0003-l0
  --exp PATH              New absolute experiment directory (must not exist)
  --base-pt PATH          Default: <repo>/checkpoints/base_o47xcbco/checkpoint_10000.pt
  --dataset-root PATH     Default: <repo>/dataset
  --gpu ID                Default: 0 (single physical GPU index or UUID)
  --early-stop BOOL       Default: false; true exercises a forced plateau fixture
  --select-best BOOL      Default: false; true checks selected/latest and last links
  --cpu-tests             Also run focused CPU regression tests before GPU launch
  --validate              Also run the unchanged complete validation/export/sim2sim pipeline
  --conda-sh PATH         Default: /home/luvbot/miniconda3/etc/profile.d/conda.sh
  --conda-env NAME         Default: active_adaption
  -h, --help
Enabled-control smoke settings are deliberately relaxed, with reward schedules
frozen ONLY for this short fixture. They are not production acceptance thresholds.
EOF
}

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd -P)"
TASK=tracking-act-0003-l0
EXP="$ROOT/projects/mimic-lite/experiments/$(date +%Y%m%d_%H%M%S)_control_smoke"
BASE_PT="$ROOT/checkpoints/base_o47xcbco/checkpoint_10000.pt"
L0_DATASET_ROOT="$ROOT/dataset"
GPU_ID=0
EARLY_STOP=false
SELECT_BEST=false
CPU_TESTS=false
VALIDATE=false
CONDA_SH=/home/luvbot/miniconda3/etc/profile.d/conda.sh
CONDA_ENV=active_adaption
while [[ $# -gt 0 ]]; do
  case "$1" in
    --cpu-tests) CPU_TESTS=true; shift; continue ;;
    --validate) VALIDATE=true; shift; continue ;;
    -h|--help) show_help; exit 0 ;;
    --task) setting=TASK ;;
    --exp) setting=EXP ;;
    --base-pt) setting=BASE_PT ;;
    --dataset-root) setting=L0_DATASET_ROOT ;;
    --gpu) setting=GPU_ID ;;
    --early-stop) setting=EARLY_STOP ;;
    --select-best) setting=SELECT_BEST ;;
    --conda-sh) setting=CONDA_SH ;;
    --conda-env) setting=CONDA_ENV ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
  [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || { echo "Missing value for $1" >&2; exit 2; }
  printf -v "$setting" '%s' "$2"
  shift 2
done
for setting in EARLY_STOP SELECT_BEST; do
  [[ "${!setting}" == true || "${!setting}" == false ]] || { echo "$setting must be true/false" >&2; exit 2; }
done
for setting in EXP BASE_PT L0_DATASET_ROOT; do
  [[ "${!setting}" == /* ]] || { echo "$setting must be absolute" >&2; exit 2; }
done
[[ ! -e "$EXP" ]] || { echo "Existing EXP; use a new directory: $EXP" >&2; exit 1; }
test -s "$BASE_PT"
cd "$ROOT"
set +u
source "$CONDA_SH"
conda activate "$CONDA_ENV"
set -u
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 MIMIC_LITE_LOCAL_ASSETS_ONLY=1
export CUDA_VISIBLE_DEVICES="$GPU_ID" MUJOCO_GL=egl L0_DATASET_ROOT
export EARLY_STOP SELECT_BEST EXP
aa-discover-projects
aa-project enable mimic_lite
mkdir -p "$EXP/records"
git rev-parse HEAD > "$EXP/records/source_commit.txt"
git status --short > "$EXP/records/source_status.txt"
if "$CPU_TESTS"; then
  python -m unittest discover -s projects/mimic-lite/tests -p 'test_training_control*.py' -v \
    2>&1 | tee "$EXP/records/cpu_tests.log"
fi
python projects/mimic-lite/scripts/prepare_l0_motion_finetune.py \
  --task "$TASK" --checkpoint "$BASE_PT" --dataset-root "$L0_DATASET_ROOT" \
  --output-dir "$EXP" --num-envs 16 --total-iters 2

options=(training_control.early_stop="$EARLY_STOP" training_control.select_best="$SELECT_BEST")
if "$EARLY_STOP" || "$SELECT_BEST"; then
  options+=(training_control.eval_every_iters=1 training_control.eval_num_envs=2 \
    'training_control.eval_seeds=[42]' training_control.min_iters=0 \
    training_control.reward_settle_iters=0 training_control.random_curriculum_settle_iters=0 \
    training_control.patience_evals=1 training_control.target_consecutive_evals=99 \
    training_control.min_rel_improvement=0.99 training_control.completion_rate_min=0 \
    training_control.abnormal_termination_rate_max=1 training_control.endpoint_regression_max=1000000000 \
    training_control.emergency.abnormal_termination_rate=1 \
    training_control.emergency.relative_score_regression=1000000000 \
    'task.reward_weight_schedule=[]')
fi
nvidia-smi
gpu_uuid=$(nvidia-smi -i "$GPU_ID" --query-gpu=uuid --format=csv,noheader)
[[ "$gpu_uuid" == GPU-* && "$gpu_uuid" != *$'\n'* ]] || { echo 'Select one GPU' >&2; exit 1; }
jobs=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader)
[[ "$jobs" != *"$gpu_uuid"* ]] || { echo "GPU $GPU_ID has an active compute job" >&2; exit 1; }
python projects/mimic-lite/scripts/train.py \
  --config-path "$EXP/configs" --config-name finetune \
  task.num_envs=16 total_iters=2 checkpoint_interval=2 upload_interval=2 wandb.mode=disabled \
  hydra.run.dir="$EXP/train" "${options[@]}" 2>&1 | tee "$EXP/records/train.log"

python - <<'PY'
from collections.abc import Mapping
from pathlib import Path
import json, os, torch
root = Path(os.environ['EXP']) / 'train'
enabled = os.environ['EARLY_STOP'] == 'true' or os.environ['SELECT_BEST'] == 'true'
latest = root / 'checkpoint_latest.pt'
state = torch.load(latest, map_location='cpu', weights_only=False)
def finite(value):
    if isinstance(value, torch.Tensor): assert torch.isfinite(value).all()
    elif isinstance(value, Mapping):
        for child in value.values(): finite(child)
    elif isinstance(value, (tuple, list)):
        for child in value: finite(child)
assert 'policy' in state and 'cfg' in state
finite(state['policy'])
if enabled:
    status = json.loads((root / 'training_control/status.json').read_text())
    last = root / 'checkpoint_last.pt'
    finite(torch.load(last, map_location='cpu', weights_only=False)['policy'])
    if os.environ['SELECT_BEST'] == 'true':
        assert status['selected_kind'] == 'best', status
        assert latest.resolve() == (root / 'checkpoint_best.pt').resolve()
    else:
        assert latest.resolve() == last.resolve()
    if os.environ['EARLY_STOP'] == 'true':
        assert status['reason'] == 'plateau' and status['actual_iteration'] < 2, status
else:
    assert latest.resolve().name == 'checkpoint_2.pt'
    assert 'training_control' not in state
    assert not (root / 'training_control').exists()
print('TRAINING_CONTROL_SMOKE_PASS', 'enabled' if enabled else 'legacy')
PY
if "$VALIDATE"; then
  bash projects/mimic-lite/scripts/validate_pretrained_finetune.sh --exp "$EXP" --gpu "$GPU_ID"
fi
printf 'Smoke artifacts: %s\n' "$EXP"
