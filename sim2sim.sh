#!/usr/bin/env bash
# Export a 21-DoF deployment ONNX from a training checkpoint, then launch the
# MuJoCo sim2sim viewer (mirrors LeggedLab_AMP/sim2sim.sh).
#
# The policy trains at 12-DoF (legs); the robot deploys at 21-DoF (12 leg + 6
# arm + 3 neck). scripts/export_onnx.py wraps the 12-leg actor into a 21-DoF
# ONNX (logs/rsl_rl/<task>/exported/amp_policy.onnx) that emits 12 leg actions
# + 9 upper-body zeros; scripts/sim2sim_l0.py loads it against the 21-DoF
# deploy XML and holds the upper body at default via fixed PD.
#
# Runs live under: logs/rsl_rl/<experiment>/<YYYY-MM-DD_HH-MM-SS[...]>/
#   model_*.pt  (export reads the checkpoint and current L0 constants)
#   -> logs/rsl_rl/<experiment>/exported/amp_policy.onnx
# Experiments: l0_flat_amp (Luvbotic-L0-AMP-Flat), and the rough variant.
#
# Requires: pip install onnxruntime
#
# Usage:
#   bash sim2sim.sh                                   # latest run, latest checkpoint
#   bash sim2sim.sh --task=l0_flat_amp                # latest run of one experiment
#   bash sim2sim.sh --load_run=2026-06-02_05-46-06    # a specific run directory
#   bash sim2sim.sh --load_run=2026-06-02_05-46-06 --checkpoint=model_700.pt
#   bash sim2sim.sh --no-mirror-equivariant            # export ablation: raw single-inference actor
#   bash sim2sim.sh --mirror-normalized-obs            # export ablation: normalize then mirror obs
#   bash sim2sim.sh --policy=logs/rsl_rl/l0_flat_amp/exported/amp_policy.onnx  # skip export
#   bash sim2sim.sh --record                          # record a video
#   bash sim2sim.sh --roll-window=20 --roll-csv=/tmp/hip_roll.csv
#   bash sim2sim.sh --leg-velocity-plot
#   bash sim2sim.sh --roll-plot                        # enable live charts (hidden by default)
#   bash sim2sim.sh -- --no-gamepad --dry-run-steps 20   # extra args after `--` go to sim2sim_l0.py

set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

LOG_ROOT="logs/rsl_rl"
PYTHON="${PYTHON:-python}"

TASK=""
LOAD_RUN=""
CHECKPOINT=""
POLICY_OVERRIDE=""
MIRROR_EQ_ARG="--mirror-equivariant"
MIRROR_OBS_ARG="--mirror-raw-obs"
RECORD=""
RECORD_DIR=""
EXTRA=()   # everything after a literal `--` is passed straight to sim2sim_l0.py

while [ $# -gt 0 ]; do
    case "$1" in
        --task=*)        TASK="${1#*=}" ;;
        --task)          shift; TASK="${1:-}" ;;
        --load_run=*)    LOAD_RUN="${1#*=}" ;;
        --load-run=*)    LOAD_RUN="${1#*=}" ;;
        --load_run)      shift; LOAD_RUN="${1:-}" ;;
        --load-run)      shift; LOAD_RUN="${1:-}" ;;
        --checkpoint=*)  CHECKPOINT="${1#*=}" ;;
        --checkpoint)    shift; CHECKPOINT="${1:-}" ;;
        --policy=*)      POLICY_OVERRIDE="${1#*=}" ;;
        --policy)        shift; POLICY_OVERRIDE="${1:-}" ;;
        --mirror-equivariant)    MIRROR_EQ_ARG="--mirror-equivariant" ;;
        --no-mirror-equivariant) MIRROR_EQ_ARG="--no-mirror-equivariant" ;;
        --mirror-raw-obs)        MIRROR_OBS_ARG="--mirror-raw-obs" ;;
        --mirror-normalized-obs) MIRROR_OBS_ARG="--mirror-normalized-obs" ;;
        --record)        RECORD="--record" ;;
        --record-dir=*)  RECORD_DIR="${1#*=}" ;;
        --record-dir)    shift; RECORD_DIR="${1:-}" ;;
        --roll-plot|--no-roll-plot) EXTRA+=("$1") ;;
        --roll-window=*|--roll-csv=*) EXTRA+=("$1") ;;
        --roll-window|--roll-csv) EXTRA+=("$1"); shift; EXTRA+=("${1:-}") ;;
        --leg-velocity-plot|--no-leg-velocity-plot) EXTRA+=("$1") ;;
        --)              shift; EXTRA+=("$@"); break ;;
        *) echo "[ERROR] Unknown argument: $1" >&2; exit 1 ;;
    esac
    shift
done

if [ -n "$POLICY_OVERRIDE" ]; then
    if [ ! -f "$POLICY_OVERRIDE" ]; then
        echo "[ERROR] Policy file not found: ${POLICY_OVERRIDE}" >&2
        exit 1
    fi
    echo "=== Launch Sim2Sim (policy=${POLICY_OVERRIDE}, skip export) ==="
    SIM_ARGS=(--policy="$POLICY_OVERRIDE")
    [ -n "$RECORD" ]     && SIM_ARGS+=("$RECORD")
    [ -n "$RECORD_DIR" ] && SIM_ARGS+=(--record-dir="$RECORD_DIR")
    exec "$PYTHON" scripts/sim2sim_l0.py "${SIM_ARGS[@]}" "${EXTRA[@]}"
fi

if [ ! -d "$LOG_ROOT" ]; then
    echo "[ERROR] No '$LOG_ROOT' directory. Train a policy first (scripts/train.py)." >&2
    exit 1
fi

# Resolve RUN_DIR (a run dir is valid if it has a checkpoint past model_0.pt).
RUN_DIR=""
if [ -n "$LOAD_RUN" ]; then
    if [ -n "$TASK" ]; then
        RUN_DIR="${LOG_ROOT}/${TASK}/${LOAD_RUN}"
    else
        for exp in "${LOG_ROOT}"/*/; do
            if [ -d "${exp}${LOAD_RUN}" ]; then
                RUN_DIR="${exp}${LOAD_RUN}"
                TASK="$(basename "$exp")"
                echo "[INFO] Auto-detected experiment: ${TASK} (contains run ${LOAD_RUN})"
                break
            fi
        done
    fi
    if [ -z "$RUN_DIR" ] || [ ! -d "$RUN_DIR" ]; then
        echo "[ERROR] Run directory not found for --load_run=${LOAD_RUN}${TASK:+ (task=${TASK})}." >&2
        exit 1
    fi
    TASK="$(basename "$(dirname "$RUN_DIR")")"
    echo "[INFO] Using requested run: ${RUN_DIR} (task=${TASK})"
else
    # No run given: pick the latest timestamp-named run that is actually TRAINED
    # (has a checkpoint past model_0). A just-started/in-progress run only has
    # model_0.pt (random init); exporting it would overwrite the shared
    # exported/amp_policy.onnx with an untrained network and the deployed robot
    # would go crazy. Skip those. Pass --load_run to select a run deterministically.
    if [ -n "$TASK" ]; then
        RUN_SEARCH_ROOTS=("${LOG_ROOT}/${TASK}")
    else
        RUN_SEARCH_ROOTS=("${LOG_ROOT}"/*)
    fi
    RUN_DIR=""
    RUN_CANDIDATES=()
    for root in "${RUN_SEARCH_ROOTS[@]}"; do
        [ -d "$root" ] || continue
        while IFS= read -r cand; do
            RUN_CANDIDATES+=("$cand")
        done < <(find "$root" -mindepth 1 -maxdepth 1 -type d -printf '%p\n' | sort -r)
    done
    if [ "${#RUN_CANDIDATES[@]}" -gt 0 ]; then
        mapfile -t RUN_CANDIDATES < <(printf '%s\n' "${RUN_CANDIDATES[@]}" | sort -r)
    fi
    for cand_dir in "${RUN_CANDIDATES[@]}"; do
        if [ "$(basename "$cand_dir")" = "exported" ]; then
            continue
        fi
        # trained if any model_<N>.pt with N>0 exists
        if ls "$cand_dir"/model_*.pt 2>/dev/null | grep -qvE 'model_0\.pt$'; then
            RUN_DIR="$cand_dir"
            break
        fi
        if ls "$cand_dir"/model_*.pt >/dev/null 2>&1; then
            echo "[INFO] Skipping in-progress run (only model_0): $(basename "$cand_dir")"
        fi
    done
    if [ -z "$RUN_DIR" ]; then
        echo "[ERROR] No trained run (checkpoint past model_0) found under ${RUN_SEARCH_ROOTS[*]}. Train longer or pass --load_run." >&2
        exit 1
    fi
    TASK="$(basename "$(dirname "$RUN_DIR")")"
    echo "[INFO] Auto-detected latest trained run: ${RUN_DIR} (task=${TASK})"
fi

RUN_NAME="$(basename "${RUN_DIR%/}")"

# 1) Export the 21-DoF deployment ONNX from the checkpoint.
echo "=== Export 21-DoF deployment ONNX (task=${TASK}, run=${RUN_NAME}${CHECKPOINT:+, ckpt=${CHECKPOINT}}) ==="
EXPORT_ARGS=(--task="$TASK" --load_run="$RUN_NAME" "$MIRROR_EQ_ARG" "$MIRROR_OBS_ARG")
[ -n "$CHECKPOINT" ] && EXPORT_ARGS+=(--checkpoint="$CHECKPOINT")
"$PYTHON" scripts/export_onnx.py "${EXPORT_ARGS[@]}"

POLICY="${LOG_ROOT}/${TASK}/exported/amp_policy.onnx"
if [ ! -f "$POLICY" ]; then
    echo "[ERROR] Export did not produce ${POLICY}" >&2
    exit 1
fi

# 2) Launch sim2sim with the exported deployment policy.
echo ""
echo "=== Launch Sim2Sim (policy=${POLICY}) ==="
SIM_ARGS=(--policy="$POLICY")
[ -n "$RECORD" ]     && SIM_ARGS+=("$RECORD")
[ -n "$RECORD_DIR" ] && SIM_ARGS+=(--record-dir="$RECORD_DIR")

exec "$PYTHON" scripts/sim2sim_l0.py "${SIM_ARGS[@]}" "${EXTRA[@]}"
