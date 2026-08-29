#!/usr/bin/env bash
# Separate L0 Stage-II task for a finished ROA student.
#
# Existing Stage-II files are not used:
#   cfg/exp/ppo/pace_star.yaml, cfg/stratify_l0.yaml, algo/ppo/module=roa_student
#
# A three-stage PPO-ROA student is converted into a matching mimic_lite_ppo
# checkpoint. A native single-stage ROA student is reused directly. Both paths
# then run stratification, PACE warmup, and STAR 5k.
#
#   bash projects/mimic-lite/scripts/run_l0_roa_stage2_pipeline.sh convert
#   bash projects/mimic-lite/scripts/run_l0_roa_stage2_pipeline.sh stratify
#   bash projects/mimic-lite/scripts/run_l0_roa_stage2_pipeline.sh pace
#   bash projects/mimic-lite/scripts/run_l0_roa_stage2_pipeline.sh star_prod
#   bash projects/mimic-lite/scripts/run_l0_roa_stage2_pipeline.sh all
set -euo pipefail

STAGE="${1:-}"
if [[ -z "${STAGE}" ]]; then
  echo "usage: $0 convert|stratify|pace|star_prod|all" >&2
  exit 1
fi
shift || true

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd -P)"
cd "${ROOT}"

NPROC="${NPROC:-2}"
NUM_ENVS="${NUM_ENVS:-8192}"
MASTER_PORT="${MASTER_PORT:-29702}"
EXP_ROOT="${EXP_ROOT:-${ROOT}/projects/mimic-lite/experiments/2026-08-26_l0_roa_stage2}"
RECORDS="${EXP_ROOT}/records"
RUNS="${EXP_ROOT}/runs"
MANIFEST="${RECORDS}/manifest.env"
SCALE="${SCALE:-}"
STAGE1_CKPT="${STAGE1_CKPT:-}"
STAGE1_FORMAT="${STAGE1_FORMAT:-ppo_roa}"
STAGE2_COM_MODE="${STAGE2_COM_MODE:-point}"
CONVERTED_CKPT="${CONVERTED_CKPT:-${RUNS}/roa_student_mimic_lite_ppo.pt}"
ROLE_MAP="${ROLE_MAP:-${RUNS}/motion_roles_roa_student.json}"
PACE_CKPT="${PACE_CKPT:-}"
PYTHON="${PYTHON:-python}"

mkdir -p "${RECORDS}" "${RUNS}"

if [[ -f "${MANIFEST}" ]]; then
  # shellcheck disable=SC1090
  source "${MANIFEST}"
fi

case "${STAGE1_FORMAT}" in
  ppo_roa)
    STRATIFY_CONFIG=stratify_l0_roa
    STAGE2_EXP=ppo/pace_star_roa
    ;;
  single_stage_roa)
    STRATIFY_CONFIG=stratify_l0
    STAGE2_EXP=ppo/pace_star
    ;;
  *)
    echo "ERROR: unknown STAGE1_FORMAT=${STAGE1_FORMAT}" >&2
    exit 1
    ;;
esac

STAGE2_REWARD_OVERRIDES=()
case "${STAGE2_COM_MODE}" in
  point)
    ;;
  polygon)
    STAGE2_REWARD_OVERRIDES+=(
      task.reward.loco.single_support_com._target_=mimic_lite.single_support_polygon_com_exp
      task.reward.loco.single_support_com.weight=2.0
      task.reward.loco.single_support_com.sigma=0.08
      task.reward.loco.single_support_com.tolerance=0.0
      task.reward.loco.feet_slip.enabled=false
    )
    ;;
  *)
    echo "ERROR: unknown STAGE2_COM_MODE=${STAGE2_COM_MODE}" >&2
    exit 1
    ;;
esac

TRAIN=(projects/mimic-lite/scripts/train.py)
CONVERT=(projects/mimic-lite/scripts/convert_roa_student_checkpoint.py)
STRATIFY=(projects/mimic-lite/scripts/stratify_l0_motions.py)

export HF_HUB_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export MIMIC_LITE_LOCAL_ASSETS_ONLY=1

require() {
  local name="$1"
  local value="$2"
  if [[ -z "${value}" ]]; then
    echo "ERROR: set ${name}" >&2
    exit 1
  fi
}

require_file() {
  local name="$1"
  local value="$2"
  require "${name}" "${value}"
  if [[ ! -f "${value}" ]]; then
    echo "ERROR: ${name} not found: ${value}" >&2
    exit 1
  fi
}

write_manifest() {
  cat > "${MANIFEST}" <<EOF
SCALE=$(printf '%q' "${SCALE:-}")
STAGE1_CKPT=$(printf '%q' "${STAGE1_CKPT:-}")
STAGE1_FORMAT=$(printf '%q' "${STAGE1_FORMAT}")
STAGE2_COM_MODE=$(printf '%q' "${STAGE2_COM_MODE}")
CONVERTED_CKPT=$(printf '%q' "${CONVERTED_CKPT:-}")
ROLE_MAP=$(printf '%q' "${ROLE_MAP:-}")
PACE_CKPT=$(printf '%q' "${PACE_CKPT:-}")
EOF
}

resolve_ckpt() {
  local dir="$1"
  if [[ -e "${dir}/checkpoint_latest.pt" ]]; then
    "${PYTHON}" -c "import os,sys; print(os.path.realpath(sys.argv[1]))" \
      "${dir}/checkpoint_latest.pt"
    return
  fi
  echo "ERROR: checkpoint_latest.pt missing in ${dir}" >&2
  exit 1
}

ddp() {
  "${PYTHON}" -m torch.distributed.run \
    --nproc_per_node="${NPROC}" \
    --master_port="${MASTER_PORT}" \
    "$@"
}

log_ddp() {
  local name="$1"
  shift
  local log="${RECORDS}/${name}.log"
  echo "=== ${name} ==="
  echo "command: python -m torch.distributed.run --nproc_per_node=${NPROC} --master_port=${MASTER_PORT} $*"
  ddp "$@" 2>&1 | tee "${log}"
}

log_py() {
  local name="$1"
  shift
  local log="${RECORDS}/${name}.log"
  echo "=== ${name} ==="
  echo "command: $*"
  "$@" 2>&1 | tee "${log}"
}

run_convert() {
  require_file STAGE1_CKPT "${STAGE1_CKPT}"
  if [[ "${STAGE1_FORMAT}" == "single_stage_roa" ]]; then
    CONVERTED_CKPT="${STAGE1_CKPT}"
    echo "=== reuse native single-stage ROA checkpoint: ${CONVERTED_CKPT} ==="
    write_manifest
    return
  fi
  echo "=== convert ROA student ${STAGE1_CKPT} -> ${CONVERTED_CKPT} ==="
  log_py convert "${PYTHON}" "${CONVERT[@]}" \
    src_checkpoint="${STAGE1_CKPT}" \
    output_path="${CONVERTED_CKPT}" \
    hydra.run.dir="${RUNS}/convert"
  require_file CONVERTED_CKPT "${CONVERTED_CKPT}"
  write_manifest
}

run_stratify() {
  require_file CONVERTED_CKPT "${CONVERTED_CKPT}"
  require SCALE "${SCALE}"
  mkdir -p "$(dirname "${ROLE_MAP}")"
  echo "=== stratify converted ROA student scale=${SCALE} ==="
  log_py stratify "${PYTHON}" "${STRATIFY[@]}" \
    --config-name "${STRATIFY_CONFIG}" \
    task=tracking-pace-star-l0 \
    task/motion=l0/filtered_v1 \
    backend=mjlab \
    checkpoint_path="${CONVERTED_CKPT}" \
    stage1_upper_position_scale="${SCALE}" \
    motion_role_output="${ROLE_MAP}" \
    stratify_trials=5 \
    task.num_envs=256 \
    hydra.run.dir="${RUNS}/stratify"
  sha256sum "${CONVERTED_CKPT}" "${ROLE_MAP}" | tee "${RECORDS}/stratify_hashes.txt"
  write_manifest
}

run_pace() {
  require_file CONVERTED_CKPT "${CONVERTED_CKPT}"
  require_file ROLE_MAP "${ROLE_MAP}"
  require SCALE "${SCALE}"
  echo "=== ROA-student PACE-only, STAR off, 500 updates ==="
  log_ddp pace "${TRAIN[@]}" \
    task=tracking-pace-star-l0 \
    task/motion=l0/filtered_v1 \
    +exp="${STAGE2_EXP}" \
    backend=mjlab \
    checkpoint_path="${CONVERTED_CKPT}" \
    +checkpoint_load_mode=transfer \
    task.command.motion_role_path="${ROLE_MAP}" \
    task.command.stage2_upper_position_scale="${SCALE}" \
    "${STAGE2_REWARD_OVERRIDES[@]}" \
    algo.star_enabled=false \
    total_iters=500 \
    task.num_envs="${NUM_ENVS}" \
    checkpoint_interval=100 \
    upload_interval=100 \
    wandb.mode=offline \
    wandb.name="l0-roa-student-stage2-pace-${STAGE2_COM_MODE}-com" \
    wandb.tags="[roa_student_stage2,pace,${STAGE2_COM_MODE}_com]" \
    hydra.run.dir="${RUNS}/pace"
  PACE_CKPT="$(resolve_ckpt "${RUNS}/pace")"
  write_manifest
  echo "PACE checkpoint=${PACE_CKPT}"
}

run_star_prod() {
  require_file PACE_CKPT "${PACE_CKPT}"
  require_file ROLE_MAP "${ROLE_MAP}"
  require SCALE "${SCALE}"
  echo "=== ROA-student PACE+STAR 5000 updates from ${PACE_CKPT} ==="
  log_ddp star_prod "${TRAIN[@]}" \
    task=tracking-pace-star-l0 \
    task/motion=l0/filtered_v1 \
    +exp="${STAGE2_EXP}" \
    backend=mjlab \
    checkpoint_path="${PACE_CKPT}" \
    +checkpoint_load_mode=resume \
    task.command.motion_role_path="${ROLE_MAP}" \
    task.command.stage2_upper_position_scale="${SCALE}" \
    "${STAGE2_REWARD_OVERRIDES[@]}" \
    algo.star_enabled=true \
    total_iters=5000 \
    task.num_envs="${NUM_ENVS}" \
    checkpoint_interval=1000 \
    upload_interval=1000 \
    wandb.mode=offline \
    wandb.name="l0-roa-student-stage2-pace-star-5k-${STAGE2_COM_MODE}-com" \
    wandb.tags="[roa_student_stage2,pace_star,${STAGE2_COM_MODE}_com]" \
    hydra.run.dir="${RUNS}/star_prod"
  echo "STAR production finished: $(resolve_ckpt "${RUNS}/star_prod")"
}

case "${STAGE}" in
  convert) run_convert ;;
  stratify) run_stratify ;;
  pace) run_pace ;;
  star_prod) run_star_prod ;;
  all)
    run_convert
    run_stratify
    run_pace
    run_star_prod
    echo "ROA_STUDENT_STAGE2_DONE"
    ;;
  *)
    echo "unknown stage: ${STAGE}" >&2
    exit 1
    ;;
esac
