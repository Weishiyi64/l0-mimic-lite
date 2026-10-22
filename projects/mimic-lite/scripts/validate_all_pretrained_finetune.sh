#!/usr/bin/env bash
# Batch validate all completed L0 motion fine-tuning experiments.
# Install at <repo>/projects/mimic-lite/scripts/validate_all_pretrained_finetune.sh
# Requires Bash >= 4.4, GNU find/coreutils, util-linux (setsid, flock), and nvidia-smi.
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd -P)"
VALIDATOR="$SCRIPT_DIR/validate_pretrained_finetune.sh"
EXP_ROOT="${EXPERIMENTS_DIR:-$ROOT/projects/mimic-lite/experiments}"
GPU_LIST="${GPUS:-0}"
JOBS="1"                 # Explicit opt-in: --jobs auto (conservative GPU sharing).
MIN_FREE_MB=4096          # Passed to validate_pretrained_finetune.sh unchanged.
SLOT_MB=8192              # Conservative per-worker capacity estimate, NOT a GPU reservation.
RESERVE_MB=4096           # Headroom for admission of an additional worker.
PER_GPU_MAX=2             # Never schedule more than two on a single GPU.
AUTO_GLOBAL_MAX=4         # Avoid excessive simultaneous EGL/CPU/IO workloads.
POLL_SECONDS=3
DRY_RUN=false
RETRY_PARTIAL=false
OVERWRITE=false
FAIL_FAST=false
SKIP_PLOTS=false
SEED="${SEED:-42}"
PLOT_WINDOW="${PLOT_WINDOW:-11}"
PLOT_PDF=false
CHECKPOINT_KIND=latest
STATE_PYTHON="${MIMIC_LITE_PYTHON:-python3}"
STATE_TOOL="$SCRIPT_DIR/experiment_state.py"

usage() {
  cat <<'EOF'
Usage:
  bash validate_all_pretrained_finetune.sh --experiments-dir DIR [options]

  --experiments-dir DIR   Recursively scan DIR for */configs/preparation.json
  --gpus 0,1              Physical NVIDIA GPU indices/UUIDs (default 0)
  --gpu 0                 Alias for --gpus (single GPU)
  --jobs 1|N|auto         Total concurrent validators (default 1: safest)
                         auto: at most 2 per GPU / 4 total, subject to VRAM checks
  --min-free-gpu-mb 4096  Mandatory free VRAM (MiB) for EVERY validator phase
  --slot-mb 8192          Auto admission budget per validator (MiB, default 8192)
  --reserve-mb 4096       Extra headroom before shared-GPU admission (MiB)
  --retry-partial         Rerun interrupted validations in separate recovery dirs;
                         original experiment/partial artifacts remain untouched
  --overwrite             Rerun ALL eligible experiments in place, replacing validation
                         outputs; preserves train/configs; exclusive with --retry-partial
  --fail-fast             Stop starting new jobs after first failure (running jobs finish)
  --no-plots              Skip reports and TensorBoard log reads (no logs required)
  --seed N                Default 42; included in reuse identity
  --plot-window N         Default 11; included in reuse identity
  --plot-pdf              Also render PDFs
  --checkpoint KIND       latest (default), best, or last; no fallback if missing
  --dry-run               List selection/results/commands; do not use GPU or modify files
  -h, --help              Show help

Eligible experiments need configs/preparation.json, configs/finetune.yaml,
configs/evaluation.yaml and train/checkpoint_<kind>.pt (default latest). Successful experiments
are skipped; partially validated experiments are skipped unless --retry-partial.
With --overwrite, complete, recovered, and partial results are all rerun in the
original experiment directory. Existing recovery directories are left untouched.

A 4096 MiB preflight check does NOT guarantee peak-memory safety.  --jobs auto
only uses conservative estimated GPU capacity and live free VRAM; for maximum
stability use the default --jobs 1.  Each subprocess runs the original validator
unchanged; GPU work, export, video, and optional plots remain inside it.
EOF
}

fail() { printf 'ERROR: %s\n' "$*" >&2; exit 2; }
need_value() { [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || fail "Missing value for $1"; }
is_uint() { [[ "$1" =~ ^[0-9]+$ ]]; }

while (( $# )); do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --dry-run) DRY_RUN=true; shift ;;
    --retry-partial) RETRY_PARTIAL=true; shift ;;
    --overwrite) OVERWRITE=true; shift ;;
    --fail-fast) FAIL_FAST=true; shift ;;
    --no-plots) SKIP_PLOTS=true; shift ;;
    --plot-pdf) PLOT_PDF=true; shift ;;
    --experiments-dir|--gpus|--gpu|--jobs|--min-free-gpu-mb|--slot-mb|--reserve-mb|--seed|--plot-window|--checkpoint)
      need_value "$@"
      case "$1" in
        --experiments-dir) EXP_ROOT="$2" ;;
        --gpus|--gpu) GPU_LIST="$2" ;;
        --jobs) JOBS="$2" ;;
        --min-free-gpu-mb) MIN_FREE_MB="$2" ;;
        --slot-mb) SLOT_MB="$2" ;;
        --reserve-mb) RESERVE_MB="$2" ;;
        --seed) SEED="$2" ;;
        --plot-window) PLOT_WINDOW="$2" ;;
        --checkpoint) CHECKPOINT_KIND="$2" ;;
      esac
      shift 2 ;;
    *) fail "Unknown option: $1 (try --help)" ;;
  esac
done
if "$OVERWRITE" && "$RETRY_PARTIAL"; then
  fail 'Cannot combine --overwrite with --retry-partial'
fi
case "$CHECKPOINT_KIND" in
  latest|best|last) ;;
  *) fail '--checkpoint must be latest, best, or last' ;;
esac
is_uint "$SEED" || fail "--seed must be nonnegative"
is_uint "$PLOT_WINDOW" && (( 10#$PLOT_WINDOW > 0 )) || fail "--plot-window must be positive"
[[ "$JOBS" == auto ]] || { is_uint "$JOBS" && (( 10#$JOBS > 0 )); } || fail "--jobs must be auto or a positive integer"
for v in MIN_FREE_MB SLOT_MB RESERVE_MB; do
  is_uint "${!v}" || fail "$v must be a nonnegative integer"
done
(( MIN_FREE_MB >= 4096 )) || fail "Minimum validation VRAM must be at least 4096 MiB"
(( SLOT_MB >= MIN_FREE_MB )) || fail "--slot-mb must be at least --min-free-gpu-mb"
(( RESERVE_MB >= MIN_FREE_MB )) || fail "--reserve-mb must be at least --min-free-gpu-mb"

EXP_ROOT="$(realpath -m -- "$EXP_ROOT")"
[[ -d "$EXP_ROOT" ]] || fail "Experiment directory does not exist: $EXP_ROOT"
[[ -f "$VALIDATOR" ]] || fail "Integrated validator missing: $VALIDATOR (put this script beside it)"
IFS=',' read -r -a GPU_IDS <<< "$GPU_LIST"
(( ${#GPU_IDS[@]} > 0 )) || fail "No GPU specified"
for i in "${!GPU_IDS[@]}"; do
  gpu="${GPU_IDS[$i]}"
  [[ -n "$gpu" && "$gpu" =~ ^([0-9]+|GPU-[A-Za-z0-9-]+)$ ]] || fail "Invalid GPU ID/UUID: $gpu"
  for j in "${!GPU_IDS[@]}"; do
    if (( j < i )) && [[ "${GPU_IDS[$j]}" == "$gpu" ]]; then fail "Duplicate GPU: $gpu"; fi
  done
done

# The previous reporting hook is optional, never silently pass unsupported args.
if "$SKIP_PLOTS" && ! grep -q -- '--no-plots' "$VALIDATOR"; then
  fail "--no-plots needs the plot-hook version of validate_pretrained_finetune.sh"
fi

# Allow checking legacy successful validations created outside this dispatcher.
if [[ -z "${MIMIC_LITE_PYTHON:-}" ]] && ! "$STATE_PYTHON" -c 'import yaml' >/dev/null 2>&1; then
  set +u
  source "${CONDA_SH:-/home/luvbot/miniconda3/etc/profile.d/conda.sh}"
  conda activate "${CONDA_ENV:-active_adaption}"
  set -u
  STATE_PYTHON=$(command -v python)
fi
validation_complete() {
  local ex="$1" source="${2:-$1}"
  local -a options=(--exp "$ex" --source "$source" --seed "$SEED" --plot-window "$PLOT_WINDOW")
  if [[ "$CHECKPOINT_KIND" != latest ]]; then options+=(--checkpoint "$CHECKPOINT_KIND"); fi
  if "$SKIP_PLOTS"; then options+=(--no-plots); fi
  if "$PLOT_PDF"; then options+=(--plot-pdf); fi
  "$STATE_PYTHON" "$STATE_TOOL" matches "${options[@]}"
}
validation_partial() {
  local ex="$1"
  [[ -e "$ex/play_base" || -e "$ex/play_tuned" || -e "$ex/export" ||
     -e "$ex/bundle" || -e "$ex/onnx/policy.onnx" || -e "$ex/records/validation_manifest.json" ]] && return 0
  [[ -d "$ex/evaluation" && -n "$(find "$ex/evaluation" -mindepth 1 -maxdepth 1 -print -quit)" ]]
}

# Read task from provenance rather than guess it from directory naming.
read_task() {
  python3 - "$1" <<'PY'
import json, sys
try:
    with open(sys.argv[1], encoding='utf-8') as f:
        x = json.load(f)
    name = x['task']
    if not isinstance(name, str) or not name.startswith(('tracking-act-', 'tracking-emotion-')) or '/' in name:
        raise ValueError('not a tracking-act-* or tracking-emotion-* experiment')
    print(name)
except (OSError, KeyError, ValueError, TypeError) as exc:
    print(f'Invalid preparation.json: {exc}', file=sys.stderr)
    sys.exit(2)
PY
}

# Never traverse existing recovery data or previous dispatcher log directories.
declare -a EXPS=() TASKS=() CLASSIFICATIONS=()
invalid=0; complete=0; partial=0
while IFS= read -r -d '' prep; do
  ex="${prep%/configs/preparation.json}"
  if [[ ! -s "$ex/configs/finetune.yaml" || ! -s "$ex/configs/evaluation.yaml" ||
        ! -s "$ex/train/checkpoint_${CHECKPOINT_KIND}.pt" ]]; then
    printf '[INVALID] %s (missing config or train/checkpoint_%s.pt)\n' "$ex" "$CHECKPOINT_KIND" >&2
    invalid=$((invalid+1)); continue
  fi
  if ! task="$(read_task "$prep")"; then
    printf '[INVALID] %s (unreadable preparation.json)\n' "$ex" >&2
    invalid=$((invalid+1)); continue
  fi
  class=PENDING
  if validation_complete "$ex"; then
    class=COMPLETE
    complete=$((complete+1))
  elif [[ -s "$ex/records/.validate_all_recovery_path" ]]; then
    recovery="$(head -n 1 "$ex/records/.validate_all_recovery_path")"
    # A previously recovered run counts as complete only with validated artifacts.
    if [[ "$recovery" == "$EXP_ROOT/.validate_all_recovery/"* ]] && validation_complete "$recovery" "$ex"; then
      class=RECOVERED
      complete=$((complete+1))
    elif validation_partial "$ex" || [[ -d "$recovery" ]]; then
      class=PARTIAL
      partial=$((partial+1))
    fi
  elif validation_partial "$ex"; then
    class=PARTIAL
    partial=$((partial+1))
  fi
  EXPS+=("$ex") TASKS+=("$task") CLASSIFICATIONS+=("$class")
done < <(find "$EXP_ROOT" \( -type d \( -name '.validate_all_*' -o -name '*.incomplete_*' \) -prune \) -o \
                     \( -type f -path '*/configs/preparation.json' -print0 \) | sort -z)

printf 'Experiment root: %s\n' "$EXP_ROOT"
printf 'Detected: %d valid | %d completed/recovered | %d partial | %d invalid\n' \
  "${#EXPS[@]}" "$complete" "$partial" "$invalid"
if (( ${#EXPS[@]} == 0 )); then fail "No eligible experiment directories found"; fi

if "$DRY_RUN"; then
  printf 'Mode: DRY RUN; GPU list: %s; jobs: %s; min free: %d MiB\n' "$GPU_LIST" "$JOBS" "$MIN_FREE_MB"
  printf 'Validation options: skip_plots=%s; overwrite=%s\n' "$SKIP_PLOTS" "$OVERWRITE"
  for k in "${!EXPS[@]}"; do
    state="${CLASSIFICATIONS[$k]}"
    if "$OVERWRITE"; then state=OVERWRITE
    elif [[ "$state" == PARTIAL ]] && "$RETRY_PARTIAL"; then state=RETRY_PARTIAL; fi
    printf '[%-13s] %-30s %s\n' "$state" "${TASKS[$k]}" "${EXPS[$k]}"
    if "$OVERWRITE"; then
      printf '  previous state: %s; replace validation outputs in this directory\n' "${CLASSIFICATIONS[$k]}"
    fi
    if [[ "$CHECKPOINT_KIND" != latest ]]; then
      printf '  checkpoint: %s\n' "${EXPS[$k]}/train/checkpoint_${CHECKPOINT_KIND}.pt"
    fi
  done
  exit 0
fi

RUN_ID="$(date +%Y%m%d_%H%M%S)_$$"
RUN_DIR="$EXP_ROOT/.validate_all_runs/$RUN_ID"
RECOVERY_ROOT="$EXP_ROOT/.validate_all_recovery/$RUN_ID"
mkdir -p "$RUN_DIR/logs" "$RUN_DIR/state"
SUMMARY="$RUN_DIR/summary.tsv"
printf 'task\tstatus\tgpu\texit_code\texperiment\toutput\tlog\n' > "$SUMMARY"
printf 'Batch logs: %s\n' "$RUN_DIR"

sanitize() { local x="$1"; x="${x//$'\t'/ }"; x="${x//$'\n'/ }"; printf '%s' "$x"; }
record() {
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$(sanitize "$1")" "$(sanitize "$2")" "$(sanitize "$3")" "$(sanitize "$4")" \
    "$(sanitize "$5")" "$(sanitize "$6")" "$(sanitize "$7")" >> "$SUMMARY"
}

declare -a QUEUE_EXPS=() QUEUE_TASKS=() QUEUE_CLASSES=()
skipped=0
unresolved_partial=0
for k in "${!EXPS[@]}"; do
  if "$OVERWRITE"; then
    printf '[OVERWRITE %s] %s\n' "${CLASSIFICATIONS[$k]}" "${EXPS[$k]}"
    QUEUE_EXPS+=("${EXPS[$k]}") QUEUE_TASKS+=("${TASKS[$k]}") QUEUE_CLASSES+=(OVERWRITE)
    continue
  fi
  case "${CLASSIFICATIONS[$k]}" in
    COMPLETE|RECOVERED)
      printf '[SKIP %s] %s\n' "${CLASSIFICATIONS[$k]}" "${EXPS[$k]}"
      record "${TASKS[$k]}" "SKIP_${CLASSIFICATIONS[$k]}" '-' '-' "${EXPS[$k]}" "${EXPS[$k]}" '-'
      skipped=$((skipped+1));;
    PARTIAL)
      if ! "$RETRY_PARTIAL"; then
        printf '[SKIP PARTIAL] %s (use --retry-partial to preserve and retry, or --overwrite to replace)\n' "${EXPS[$k]}" >&2
        record "${TASKS[$k]}" SKIP_PARTIAL '-' '-' "${EXPS[$k]}" '-' '-'
        skipped=$((skipped+1))
        unresolved_partial=$((unresolved_partial+1))
        continue
      fi
      QUEUE_EXPS+=("${EXPS[$k]}") QUEUE_TASKS+=("${TASKS[$k]}") QUEUE_CLASSES+=(PARTIAL);;
    *)
      QUEUE_EXPS+=("${EXPS[$k]}") QUEUE_TASKS+=("${TASKS[$k]}") QUEUE_CLASSES+=(PENDING);;
  esac
done

# Each worker is placed in its own Linux session. Ctrl+C terminates child
# Python/MJLab/ONNX processes, not just the outer Bash validator.
declare -A PID_ORIGIN=() PID_TARGET=() PID_TASK=() PID_GPU_IDX=() PID_LOG=() PID_STATE=()
running=0; succeeded=0; failed=0; locked=0
terminate_children() {
  local pid pgid own_pgid
  own_pgid="$(ps -o pgid= -p $$ | tr -d ' ')"
  for pid in "${!PID_TASK[@]}"; do
    pgid="$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ')"
    if [[ -n "$pgid" && "$pgid" == "$pid" && "$pgid" != "$own_pgid" ]]; then
      kill -TERM -- "-$pgid" 2>/dev/null || true
    else
      kill -TERM "$pid" 2>/dev/null || true
    fi
  done
  for pid in "${!PID_TASK[@]}"; do wait "$pid" 2>/dev/null || true; done
}
on_exit() {
  local status=$?
  trap - EXIT INT TERM
  if (( running > 0 )); then
    printf '\nStopping %d active validation process(es)...\n' "$running" >&2
    terminate_children
  fi
  exit "$status"
}
trap 'exit 130' INT
trap 'exit 143' TERM
trap on_exit EXIT

# Only auto-share a GPU when its current free memory can also absorb an extra
# estimated worker AND preserve the minimum free VRAM preflight requirement.
choose_gpu() {
  local i busy cap free needed score best_score=-1
  SELECTED_IDX=-1
  for i in "${!GPU_IDS[@]}"; do
    busy="${GPU_BUSY[$i]}"; cap="${GPU_CAPS[$i]}"
    (( cap > busy )) || continue
    free="$(gpu_free_mb "${GPU_IDS[$i]}")" || continue
    if (( busy == 0 )); then
      needed="$MIN_FREE_MB"
    else
      needed=$((RESERVE_MB + SLOT_MB * (busy + 1)))
    fi
    (( free >= needed )) || continue
    # Favor the least occupied GPU first; then favor higher free VRAM.
    score=$((free - busy * SLOT_MB * 100))
    if (( SELECTED_IDX < 0 || score > best_score )); then
      SELECTED_IDX="$i"; best_score="$score"
    fi
  done
  (( SELECTED_IDX >= 0 ))
}

start_job() {
  local index="$1" gi="$2" src task klass target rel status_file logfile
  src="${QUEUE_EXPS[$index]}"; task="${QUEUE_TASKS[$index]}"; klass="${QUEUE_CLASSES[$index]}"
  target="$src"
  if [[ "$klass" == PARTIAL ]]; then
    rel="${src#"$EXP_ROOT"/}"
    target="$RECOVERY_ROOT/$rel"
    mkdir -p "$target/configs"
    cp -a -- "$src/configs/." "$target/configs/"
    ln -s -- "$src/train" "$target/train"
  fi
  status_file="$RUN_DIR/state/${index}.rc"
  logfile="$RUN_DIR/logs/${index}_$(basename "$src").log"
  local -a flags=()
  flags+=(--seed "$SEED" --plot-window "$PLOT_WINDOW")
  if [[ "$CHECKPOINT_KIND" != latest ]]; then flags+=(--checkpoint "$CHECKPOINT_KIND"); fi
  if "$SKIP_PLOTS"; then flags+=(--no-plots); fi
  if "$PLOT_PDF"; then flags+=(--plot-pdf); fi
  printf '[START] %-30s GPU=%s %s\n' "$task" "${GPU_IDS[$gi]}" "$target"

  # Worker holds an exclusive per-source experiment lock throughout validate;
  # file lock automatically releases on every exit, including SIGKILL.
  # bash -c receives all paths as separate quoted args (spaces supported).
  setsid bash -c '
    set -Eeuo pipefail
    validator="$1"; source_exp="$2"; target_exp="$3"; log="$4"; state="$5"; gpu="$6"; min_mb="$7"
    state_python="$8"; state_tool="$9"; overwrite="${10}"
    shift 10
    # Keep the lock held through final artifact checks and status recording.
    exec {lock_fd}>"$source_exp/.validate_all.lock"
    if ! flock -n "$lock_fd"; then
      printf "Another validation process holds the lock: %s\n" "$source_exp" >"$log"
      printf "75\n" >"${state}.$$"
      mv -f -- "${state}.$$" "$state"
      exit 75
    fi
    # Mutation options belong only to the validator, never to provenance matching.
    validator_flags=()
    if "$overwrite"; then validator_flags+=(--overwrite); fi
    # Preserve the exact invocation so a failed report can be traced to the
    # actual plot mode, rather than inferred from the requested command.
    printf "COMMAND:" >"$log"
    printf " %q" bash "$validator" --exp "$target_exp" --gpu "$gpu" --min-free-gpu-mb "$min_mb" "$@" "${validator_flags[@]}" >>"$log"
    printf "\n" >>"$log"
    set +e
    # Use recorded source checkpoint; avoid terminal leftovers across experiments.
    env -u BASE_PT -u TUNED_PT -u PLOT_OUTPUT \
      bash "$validator" --exp "$target_exp" --gpu "$gpu" --min-free-gpu-mb "$min_mb" "$@" "${validator_flags[@]}" >>"$log" 2>&1
    rc=$?
    set -e
    if (( rc == 0 )) && ! "$state_python" "$state_tool" matches --exp "$target_exp" --source "$source_exp" "$@" >>"$log" 2>&1; then
      echo "Validation outputs or model provenance are incomplete/stale" >>"$log"
      rc=90
    fi
    if (( rc == 0 )); then
      mkdir -p "$target_exp/records"
      printf "validated_at=%s\n" "$(date -Is)" > "$target_exp/records/.validate_all_success"
      if [[ "$target_exp" != "$source_exp" ]]; then
        mkdir -p "$source_exp/records"
        printf "%s\n" "$target_exp" > "$source_exp/records/.validate_all_recovery_path"
      fi
    fi
    printf "%s\n" "$rc" >"${state}.$$"
    mv -f -- "${state}.$$" "$state"
    exit "$rc"
  ' _ "$VALIDATOR" "$src" "$target" "$logfile" "$status_file" "${GPU_IDS[$gi]}" "$MIN_FREE_MB" "$STATE_PYTHON" "$STATE_TOOL" "$OVERWRITE" "${flags[@]}" &
  local pid="$!"
  PID_ORIGIN[$pid]="$src"; PID_TARGET[$pid]="$target"; PID_TASK[$pid]="$task"
  PID_GPU_IDX[$pid]="$gi"; PID_LOG[$pid]="$logfile"; PID_STATE[$pid]="$status_file"
  GPU_BUSY[$gi]=$((GPU_BUSY[$gi]+1))
  running=$((running+1))
  record "$task" STARTED "${GPU_IDS[$gi]}" '-' "$src" "$target" "$logfile"
}

reap_jobs() {
  local pid rc gi src target task log state
  for pid in "${!PID_TASK[@]}"; do
    state="${PID_STATE[$pid]}"
    if [[ -f "$state" ]] || ! kill -0 "$pid" 2>/dev/null; then
      if wait "$pid"; then rc=0; else rc="$?"; fi
      if [[ -f "$state" ]]; then rc="$(head -n 1 "$state")"; fi
      src="${PID_ORIGIN[$pid]}"; target="${PID_TARGET[$pid]}"; task="${PID_TASK[$pid]}"
      gi="${PID_GPU_IDX[$pid]}"; log="${PID_LOG[$pid]}"
      GPU_BUSY[$gi]=$((GPU_BUSY[$gi]-1))
      running=$((running-1))
      if (( rc == 0 )) && validation_complete "$target" "$src"; then
        succeeded=$((succeeded+1))
        printf '[PASS]  %-30s GPU=%s\n' "$task" "${GPU_IDS[$gi]}"
        record "$task" PASS "${GPU_IDS[$gi]}" 0 "$src" "$target" "$log"
      elif (( rc == 75 )); then
        locked=$((locked+1))
        printf '[LOCKED] %-30s %s\n' "$task" "$src" >&2
        record "$task" LOCKED "${GPU_IDS[$gi]}" "$rc" "$src" "$target" "$log"
      else
        failed=$((failed+1))
        printf '[FAIL]  %-30s exit=%s  log=%s\n' "$task" "$rc" "$log" >&2
        tail -n 8 "$log" >&2 || true
        record "$task" FAILED "${GPU_IDS[$gi]}" "$rc" "$src" "$target" "$log"
      fi
      unset 'PID_ORIGIN[$pid]' 'PID_TARGET[$pid]' 'PID_TASK[$pid]' \
        'PID_GPU_IDX[$pid]' 'PID_LOG[$pid]' 'PID_STATE[$pid]'
    fi
  done
}

pending="${#QUEUE_EXPS[@]}"; next=0
if (( pending == 0 )); then
  printf 'No pending validations; skipped=%d, partial_unresolved=%d, invalid=%d; summary: %s\n' \
    "$skipped" "$unresolved_partial" "$invalid" "$SUMMARY"
  (( unresolved_partial == 0 )) || exit 1
  exit 0
fi
command -v nvidia-smi >/dev/null || fail "nvidia-smi is unavailable"
command -v setsid >/dev/null || fail "setsid is unavailable"
command -v flock >/dev/null || fail "flock is unavailable"
command -v python3 >/dev/null || fail "python3 is unavailable"

# GPU capacities are computed at startup and capped; live VRAM is checked at launch.
gpu_free_mb() {
  local raw
  raw="$(nvidia-smi -i "$1" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null)" || return 1
  raw="${raw//[[:space:]]/}"
  [[ "$raw" =~ ^[0-9]+$ ]] || return 1
  printf '%s' "$raw"
}
declare -a GPU_CAPS=() GPU_BUSY=() GPU_UUIDS=()
gpu_capacity_total=0
GPU_LOCK_DIR="${MIMIC_LITE_GPU_LOCK_DIR:-${TMPDIR:-/tmp}/mimic-lite-validation-$UID}"
mkdir -p "$GPU_LOCK_DIR"
for i in "${!GPU_IDS[@]}"; do
  uuid="$(nvidia-smi -i "${GPU_IDS[$i]}" --query-gpu=uuid --format=csv,noheader 2>/dev/null)" || fail "Cannot identify GPU ${GPU_IDS[$i]}"
  uuid="${uuid//[[:space:]]/}"
  [[ "$uuid" == GPU-* ]] || fail "Unexpected UUID for GPU ${GPU_IDS[$i]}: $uuid"
  for old in "${GPU_UUIDS[@]}"; do
    [[ "$uuid" != "$old" ]] || fail "The --gpus list references the same physical GPU twice ($uuid)"
  done
  GPU_UUIDS+=("$uuid")
  # Serialize capacity accounting across dispatchers, while retaining sharing
  # among workers inside this dispatcher. A kernel lock releases on every exit.
  exec {gpu_lease}>"$GPU_LOCK_DIR/$uuid.lock"
  if ! flock -n "$gpu_lease"; then
    GPU_CAPS+=(0) GPU_BUSY+=(0)
    printf 'GPU %s: another batch dispatcher owns its scheduler lease\n' "${GPU_IDS[$i]}"
    continue
  fi
  free="$(gpu_free_mb "${GPU_IDS[$i]}")" || fail "Cannot read free VRAM for GPU ${GPU_IDS[$i]}"
  if (( free < MIN_FREE_MB )); then cap=0
  elif [[ "$JOBS" == "1" ]]; then cap=1
  else
    cap=$(((free-RESERVE_MB)/SLOT_MB))
    (( cap < 1 )) && cap=1
    (( cap > PER_GPU_MAX )) && cap="$PER_GPU_MAX"
  fi
  GPU_CAPS+=("$cap") GPU_BUSY+=(0)
  gpu_capacity_total=$((gpu_capacity_total+cap))
  printf 'GPU %-12s: free=%d MiB, scheduler capacity=%d\n' "${GPU_IDS[$i]}" "$free" "$cap"
done
(( gpu_capacity_total > 0 )) || fail "No GPU has ${MIN_FREE_MB} MiB free and an available scheduler lease"
if [[ "$JOBS" == auto ]]; then
  TOTAL_JOBS="$gpu_capacity_total"
  (( TOTAL_JOBS > AUTO_GLOBAL_MAX )) && TOTAL_JOBS="$AUTO_GLOBAL_MAX"
else
  TOTAL_JOBS="$((10#$JOBS))"
  (( TOTAL_JOBS > gpu_capacity_total )) && TOTAL_JOBS="$gpu_capacity_total"
fi
printf 'Max concurrent validators: %d (VRAM checks also applied before each start)\n' "$TOTAL_JOBS"
if ! grep -q '# L0_TB_PLOT_HOOK_V1' "$VALIDATOR"; then
  printf 'NOTICE: Current validator has no TensorBoard plot hook; plots will not be generated.\n'
fi

printf 'Queue: %d experiment(s); skipped: %d\n' "$pending" "$skipped"
wait_cycles_without_gpu=0
while (( next < pending || running > 0 )); do
  reap_jobs
  started=false
  while (( next < pending && running < TOTAL_JOBS )); do
    if "$FAIL_FAST" && (( failed > 0 )); then break; fi
    if ! choose_gpu; then break; fi
    start_job "$next" "$SELECTED_IDX"
    next=$((next+1))
    started=true
  done
  if "$FAIL_FAST" && (( failed > 0 && running == 0 )); then
    printf '[FAIL_FAST] %d pending experiment(s) were not started\n' "$((pending-next))" >&2
    break
  fi
  if (( running == 0 && next < pending )); then
    # No active workers can release memory; avoid hanging forever if the GPU
    # is occupied by external jobs or free VRAM has fallen below 4096 MiB.
    printf '[BLOCKED] All selected GPUs are below admission threshold; %d task(s) remain.\n' "$((pending-next))" >&2
    break
  fi
  if (( running > 0 )); then sleep "$POLL_SECONDS"; fi
done
reap_jobs
printf '\nBatch summary: PASSED=%d SKIPPED=%d LOCKED=%d FAILED=%d NOT_STARTED=%d PARTIAL_UNRESOLVED=%d INVALID=%d\n' \
  "$succeeded" "$skipped" "$locked" "$failed" "$((pending-next))" "$unresolved_partial" "$invalid"
printf 'Summary: %s\nLogs: %s\n' "$SUMMARY" "$RUN_DIR/logs"
(( failed == 0 && locked == 0 && next == pending && unresolved_partial == 0 )) || exit 1
