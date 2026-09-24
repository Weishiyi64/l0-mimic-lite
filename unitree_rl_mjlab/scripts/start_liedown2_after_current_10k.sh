#!/usr/bin/env bash
# CPU-only supervisor for the current terminal-hold run. It starts LieDown_2
# only after a valid model_10000.pt exists. If the current run exits early,
# it retries terminal-hold once from scratch before giving up.

set -Eeuo pipefail

project_dir="/home/luvbotic/mimic_fall_get_up_lrc_mimic/unitree_rl_mjlab"
python_bin="/home/luvbotic/miniconda3/envs/unitree_rl_mjlab/bin/python"
log_root="${project_dir}/logs/rsl_rl/l0_v2_tracking"

current_pid=2063041
current_run="${log_root}/2026-09-23_19-07-48_liedown_terminal_hold_mimicobs114_nocom_newcollision_8192env_10k_from_scratch_nanguard"
terminal_motion="${project_dir}/src/assets/motions/l0_v2/l0_LieDown_new_tracking_terminal_hold.npz"
terminal_restart_name="liedown_terminal_hold_mimicobs114_nocom_newcollision_8192env_10k_watchdog_restart_nanguard"
liedown2_motion="${project_dir}/src/assets/motions/l0_v2/l0_LieDown_2_tracking.npz"
liedown2_run_name="liedown_2_mimicobs114_nocom_newcollision_8192env_10k_from_scratch_nanguard"

watchdog_dir="${project_dir}/logs/watchdogs"
stop_file="${watchdog_dir}/STOP_liedown_terminal_then_liedown2"
lock_file="${watchdog_dir}/liedown_terminal_then_liedown2.lock"

mkdir -p "${watchdog_dir}"
exec 9>"${lock_file}"
if ! flock -n 9; then
  echo "[$(date '+%F %T')] Another watchdog instance already holds ${lock_file}."
  exit 3
fi

log() {
  echo "[$(date '+%F %T')] $*"
}

cancel_if_requested() {
  if [[ -e "${stop_file}" ]]; then
    log "Stop marker found at ${stop_file}; exiting without starting another training."
    exit 0
  fi
}

wait_for_pid() {
  local pid="$1"
  local label="$2"
  log "Waiting for ${label}, PID ${pid}. Watchdog itself is CPU-only."
  while kill -0 "${pid}" 2>/dev/null; do
    cancel_if_requested
    sleep 60
  done
  log "${label}, PID ${pid}, has exited."
}

valid_final_checkpoint() {
  local run_dir="$1"
  local checkpoint="${run_dir}/model_10000.pt"
  [[ -s "${checkpoint}" ]] || return 1
  CUDA_VISIBLE_DEVICES="" "${python_bin}" -c \
    'import sys, torch; d=torch.load(sys.argv[1], map_location="cpu", weights_only=False); assert int(d.get("iter", -1)) == 10000' \
    "${checkpoint}"
}

run_terminal_restart_once() {
  cancel_if_requested
  log "Current run ended without a valid model_10000.pt; restarting terminal-hold once from scratch."
  cd "${project_dir}"
  set +e
  PYTHONPATH="${project_dir}${PYTHONPATH:+:${PYTHONPATH}}" \
  MPLCONFIGDIR="/tmp/matplotlib-l0v2-terminal-hold-watchdog" \
  "${python_bin}" scripts/train.py \
    L0_V2_mimic_wo_estimation \
    --motion-file "${terminal_motion}" \
    --env.scene.num-envs 8192 \
    --agent.resume False \
    --agent.max-iterations 10001 \
    --agent.save-interval 250 \
    --agent.run-name "${terminal_restart_name}" \
    --enable-nan-guard True \
    --video False
  local status=$?
  set -e
  log "Terminal-hold restart exited with status ${status}."

  local restart_run
  restart_run="$(find "${log_root}" -maxdepth 1 -type d -name "*_${terminal_restart_name}" -printf '%T@ %p\n' | sort -n | tail -1 | cut -d' ' -f2-)"
  if [[ ${status} -ne 0 || -z "${restart_run}" ]] || ! valid_final_checkpoint "${restart_run}"; then
    log "Restart did not produce a valid model_10000.pt; stopping to avoid an infinite crash loop."
    exit 4
  fi
  log "Validated terminal-hold checkpoint: ${restart_run}/model_10000.pt"
}

start_liedown2() {
  cancel_if_requested
  log "Starting independent LieDown_2 training from scratch."
  cd "${project_dir}"
  exec env \
    PYTHONPATH="${project_dir}${PYTHONPATH:+:${PYTHONPATH}}" \
    MPLCONFIGDIR="/tmp/matplotlib-l0v2-liedown2" \
    "${python_bin}" scripts/train.py \
      L0_V2_mimic_wo_estimation \
      --motion-file "${liedown2_motion}" \
      --env.scene.num-envs 8192 \
      --agent.resume False \
      --agent.max-iterations 10001 \
      --agent.save-interval 250 \
      --agent.run-name "${liedown2_run_name}" \
      --enable-nan-guard True \
      --video False
}

rm -f "${stop_file}"
wait_for_pid "${current_pid}" "current terminal-hold training"
cancel_if_requested

if valid_final_checkpoint "${current_run}"; then
  log "Validated current terminal-hold checkpoint: ${current_run}/model_10000.pt"
else
  run_terminal_restart_once
fi

start_liedown2
