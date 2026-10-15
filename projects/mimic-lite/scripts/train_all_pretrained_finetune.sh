#!/usr/bin/env bash
# Run all seven L0 action fine-tuning tasks sequentially.
# Place this file at: <repo>/projects/mimic-lite/scripts/train_all_pretrained_finetune.sh
# The existing train_pretrained_finetune.sh performs preparation, smoke test,
# capacity test, full training and finite-checkpoint validation for each task.
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd -P)"
TRAIN_SCRIPT="$SCRIPT_DIR/train_pretrained_finetune.sh"

# Fixed requirements. Do not rely on inherited TRAIN_NUM_ENVS/TOTAL_ITERS.
TRAIN_NUM_ENVS=4096
TOTAL_ITERS=1500
EARLY_STOP="${EARLY_STOP:-false}"
SELECT_BEST="${SELECT_BEST:-false}"
CONTROL_CONFIG="${CONTROL_CONFIG:-}"
STATE_PYTHON="${MIMIC_LITE_PYTHON:-python3}"

GPU_ID="${GPU_ID:-0}"
SEED="${SEED:-42}"
DATASET_ROOT="${L0_DATASET_ROOT:-$ROOT/dataset}"
BASE_PT="${BASE_PT:-$ROOT/checkpoints/base_o47xcbco/checkpoint_10000.pt}"
BATCH_ROOT="${BATCH_ROOT:-$ROOT/projects/mimic-lite/experiments/batch_$(date +%Y%m%d_%H%M%S)_$$}"
DRY_RUN=false
RETRY_INCOMPLETE=false
CONTINUE_ON_ERROR=false

usage() {
  cat <<'EOF'
Usage: bash train_all_pretrained_finetune.sh [options]

  --gpu ID                 Physical GPU index / UUID (default: 0)
  --seed N                 Random seed (default: 42)
  --batch-root PATH        Parent directory for all seven experiments
  --dataset-root PATH      Dataset directory (default: <repo>/dataset)
  --base-pt PATH           Pretrained PyTorch checkpoint
  --num-envs N             Default 4096; ignores inherited TRAIN_NUM_ENVS
  --total-iters N          Default 1500; original reward maturity may exceed this budget
  --early-stop BOOL        Default false (or EARLY_STOP); forwarded to formal training
  --select-best BOOL       Default false (or SELECT_BEST)
  --control-config PATH    Optional parameter YAML (or CONTROL_CONFIG)
  --dry-run                Check inputs and print commands; do not train
  --retry-incomplete       Archive a prior incomplete task directory and rerun it
  --continue-on-error      Try remaining tasks when one fails (default: stop)
  -h, --help               Show this message

TRAIN_NUM_ENVS=4096, TOTAL_ITERS=1500 are the defaults. All other training
settings come from train_pretrained_finetune.sh and source checkpoint.
Use CONDA_SH, CONDA_ENV, CAPACITY_NUM_ENVS, CHECKPOINT_INTERVAL, etc. to
apply the existing integrated script's optional environment overrides.
Reusing --batch-root skips tasks only when their completion marker, request,
source hashes and checkpoint files still match.
EOF
}

require_value() {
  if [[ $# -lt 2 || -z "$2" || "$2" == --* ]]; then
    echo "Missing value for $1" >&2
    exit 2
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --dry-run) DRY_RUN=true; shift ;;
    --retry-incomplete) RETRY_INCOMPLETE=true; shift ;;
    --continue-on-error) CONTINUE_ON_ERROR=true; shift ;;
    --gpu|--seed|--batch-root|--dataset-root|--base-pt|--num-envs|--total-iters|--early-stop|--select-best|--control-config)
      require_value "$@"
      case "$1" in
        --gpu) GPU_ID="$2" ;;
        --seed) SEED="$2" ;;
        --batch-root) BATCH_ROOT="$2" ;;
        --dataset-root) DATASET_ROOT="$2" ;;
        --base-pt) BASE_PT="$2" ;;
        --num-envs) TRAIN_NUM_ENVS="$2" ;;
        --total-iters) TOTAL_ITERS="$2" ;;
        --early-stop) EARLY_STOP="$2" ;;
        --select-best) SELECT_BEST="$2" ;;
        --control-config) CONTROL_CONFIG="$2" ;;
      esac
      shift 2 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

# Interpret relative paths from repository root, not the calling directory.
abs_from_root() {
  case "$1" in
    /*) realpath -m -- "$1" ;;
    *) realpath -m -- "$ROOT/$1" ;;
  esac
}
DATASET_ROOT="$(abs_from_root "$DATASET_ROOT")"
BASE_PT="$(abs_from_root "$BASE_PT")"
BATCH_ROOT="$(abs_from_root "$BATCH_ROOT")"
if [[ -n "$CONTROL_CONFIG" ]]; then
  CONTROL_CONFIG="$(abs_from_root "$CONTROL_CONFIG")"
  [[ -s "$CONTROL_CONFIG" ]] || { echo "Missing control config: $CONTROL_CONFIG" >&2; exit 2; }
fi
for value in "$EARLY_STOP" "$SELECT_BEST"; do
  [[ "$value" == true || "$value" == false ]] || { echo 'Controls must be true/false' >&2; exit 2; }
done
for value in "$TRAIN_NUM_ENVS" "$TOTAL_ITERS"; do
  [[ "$value" =~ ^[1-9][0-9]*$ ]] || { echo 'Budget and envs must be positive integers' >&2; exit 2; }
done

[[ "$SEED" =~ ^[0-9]+$ ]] || { echo "--seed must be a nonnegative integer" >&2; exit 2; }
[[ -f "$TRAIN_SCRIPT" ]] || { echo "Missing integrated script: $TRAIN_SCRIPT" >&2; exit 2; }
[[ -s "$BASE_PT" ]] || { echo "Missing/empty pretrained PT: $BASE_PT" >&2; exit 2; }
[[ -d "$DATASET_ROOT" ]] || { echo "Missing dataset directory: $DATASET_ROOT" >&2; exit 2; }

TASKS=(
  tracking-act-0002-l0
  tracking-act-0003-l0
  tracking-act-0004-respect-l0
  tracking-act-0004-standup-l0
  tracking-act-0010-l0
  tracking-act-0015-l0
  tracking-act-0023-l0
)

# Check all seven input tasks/datasets before using the GPU.
for task in "${TASKS[@]}"; do
  yaml="$ROOT/projects/mimic-lite/cfg/task/${task}.yaml"
  [[ -f "$yaml" ]] || { echo "Missing task config: $yaml" >&2; exit 2; }
  [[ "$task" =~ ^tracking-act-([0-9]{4})(-[a-z]+)?-l0$ ]] || {
    echo "Unexpected task name: $task" >&2; exit 2;
  }
  dataset_dir="$DATASET_ROOT/ACT-${BASH_REMATCH[1]}"
  [[ -s "$dataset_dir/manifest.json" ]] || {
    echo "Missing dataset manifest: $dataset_dir/manifest.json" >&2; exit 2;
  }
  [[ -n "$(find "$dataset_dir" -maxdepth 1 -type f -name '*.npz' -print -quit)" ]] || {
    echo "No NPZ file under $dataset_dir" >&2; exit 2;
  }
done

printf 'Repository: %s\nDataset: %s\nBase PT: %s\nBatch: %s\nGPU: %s  Seed: %s\n' \
  "$ROOT" "$DATASET_ROOT" "$BASE_PT" "$BATCH_ROOT" "$GPU_ID" "$SEED"
printf 'Tasks: %s  |  parallel environments: %s  |  maximum updates: %s\n\n' \
  "${#TASKS[@]}" "$TRAIN_NUM_ENVS" "$TOTAL_ITERS"

if ! "$DRY_RUN"; then
  if [[ -z "${MIMIC_LITE_PYTHON:-}" ]] && ! "$STATE_PYTHON" -c 'import yaml' >/dev/null 2>&1; then
    set +u
    source "${CONDA_SH:-/home/luvbot/miniconda3/etc/profile.d/conda.sh}"
    conda activate "${CONDA_ENV:-active_adaption}"
    set -u
    STATE_PYTHON=$(command -v python)
  fi
  mkdir -p -- "$BATCH_ROOT/logs"
  EVENTS="$BATCH_ROOT/batch_events.tsv"
  if [[ ! -e "$EVENTS" ]]; then
    printf 'timestamp\ttask\tstatus\texperiment\n' > "$EVENTS"
  fi
fi

record_event() {
  printf '%s\t%s\t%s\t%s\n' "$(date -Is)" "$1" "$2" "$3" >> "$EVENTS"
}

failed=0
completed=0
skipped=0
for idx in "${!TASKS[@]}"; do
  task="${TASKS[$idx]}"
  exp="$BATCH_ROOT/$task"
  marker="$exp/.batch_train_success"
  log="$BATCH_ROOT/logs/${task}.log"

  printf '\n[%d/%d] %s\n' "$((idx + 1))" "${#TASKS[@]}" "$task"
  args=(
    --task "$task"
    --dataset-root "$DATASET_ROOT"
    --base-pt "$BASE_PT"
    --exp "$exp"
    --gpu "$GPU_ID"
    --seed "$SEED"
    --num-envs "$TRAIN_NUM_ENVS"
    --total-iters "$TOTAL_ITERS"
    --early-stop "$EARLY_STOP"
    --select-best "$SELECT_BEST"
  )
  [[ -z "$CONTROL_CONFIG" ]] || args+=(--control-config "$CONTROL_CONFIG")

  if "$DRY_RUN"; then
    printf 'DRY RUN: bash %q' "$TRAIN_SCRIPT"
    printf ' %q' "${args[@]}"
    printf '\n'
    continue
  fi

  request="$BATCH_ROOT/logs/${task}.request.json"
  request_args=(--exp "$exp" --task "$task" --dataset-root "$DATASET_ROOT" --base-pt "$BASE_PT"
    --seed "$SEED" --num-envs "$TRAIN_NUM_ENVS" --total-iters "$TOTAL_ITERS"
    --early-stop "$EARLY_STOP" --select-best "$SELECT_BEST" --training-request "$request")
  [[ -z "$CONTROL_CONFIG" ]] || request_args+=(--control-config "$CONTROL_CONFIG")
  "$STATE_PYTHON" "$SCRIPT_DIR/experiment_state.py" train-request "${request_args[@]}"
  if [[ -f "$marker" ]] && "$STATE_PYTHON" "$SCRIPT_DIR/experiment_state.py" train-matches \
        --exp "$exp" --training-request "$request"; then
    echo "SKIP: this task completed in the same batch."
    record_event "$task" SKIPPED "$exp"
    skipped=$((skipped + 1))
    continue
  fi

  if [[ -e "$exp" ]]; then
    if "$RETRY_INCOMPLETE"; then
      archive="${exp}.incomplete_$(date +%Y%m%d_%H%M%S)_$$"
      echo "Archiving incomplete experiment: $exp -> $archive"
      mv -- "$exp" "$archive"
      "$STATE_PYTHON" "$SCRIPT_DIR/experiment_state.py" relocate-links --exp "$archive" --source "$exp"
    else
      echo "Incomplete experiment already exists: $exp" >&2
      echo "Use --retry-incomplete to archive and rerun it, or a fresh --batch-root." >&2
      exit 2
    fi
  fi

  record_event "$task" STARTED "$exp"
  # pipefail ensures an error in the integrated trainer is not hidden by tee.
  if bash "$TRAIN_SCRIPT" "${args[@]}" 2>&1 | tee "$log"; then
    if [[ -s "$exp/train/checkpoint_latest.pt" ]]; then
      "$STATE_PYTHON" "$SCRIPT_DIR/experiment_state.py" train-marker --exp "$exp" --training-request "$request"
      "$STATE_PYTHON" "$SCRIPT_DIR/experiment_state.py" outcome --exp "$exp" > "$exp/records/training_outcome.json"
      record_event "$task" PASSED "$exp"
      completed=$((completed + 1))
      echo "TRAINING PASS: $task"
      continue
    fi
    echo "Integrated script returned success but no final checkpoint: $exp" >&2
  else
    echo "TRAINING FAILED: $task (see $log)" >&2
  fi

  record_event "$task" FAILED "$exp"
  failed=$((failed + 1))
  if ! "$CONTINUE_ON_ERROR"; then
    echo "Stopped at $task; other tasks were not started." >&2
    exit 1
  fi
done

printf '\nBatch summary: passed=%d skipped=%d failed=%d (total=%d)\n' \
  "$completed" "$skipped" "$failed" "${#TASKS[@]}"
printf 'Status: %s\nLogs: %s\n' "$BATCH_ROOT/batch_events.tsv" "$BATCH_ROOT/logs"
(( failed == 0 )) || exit 1
