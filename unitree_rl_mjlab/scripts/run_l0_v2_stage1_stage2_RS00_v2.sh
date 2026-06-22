#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="/home/luvbotic/jackzhang/KungFuAthleteBot/unitree_rl_mjlab"
MOTION_FILE="src/assets/motions/l0_v2/dance1_subject2_pure_mimic_policy_30k_recorded.npz"

# 使用 conda 环境
source ~/miniconda3/bin/activate unitree_rl_mjlab
PYTHON=$(which python)

echo "[INFO] Using Python: $PYTHON"
echo "[INFO] Repo dir: $REPO_DIR"
echo "[INFO] Motion file: $MOTION_FILE"
echo "[INFO] Config: recovery_roll_body_names=(), tracking_standing_weight=(1.0, 1.0)"

cd "$REPO_DIR"

# ============ Stage I ============
STAGE1_NAME="L0_V2-Stage-I-wo_estimation_RS00_v2_$(date +%Y%m%d_%H%M%S)"
STAGE1_LOG="logs/pipeline_${STAGE1_NAME}.log"
STAGE1_PID_FILE="logs/pipeline_${STAGE1_NAME}.pid"

mkdir -p logs

echo "[$(date '+%F %T')] Starting Stage I: L0_V2-Stage-I-wo_estimation (30k iterations with RS00 v2 config)" | tee "$STAGE1_LOG"
echo "[$(date '+%F %T')] Motion file: $MOTION_FILE" | tee -a "$STAGE1_LOG"
echo "[$(date '+%F %T')] Config: recovery_roll_body_names=(), tracking_standing_weight=(1.0, 1.0)" | tee -a "$STAGE1_LOG"

setsid env \
  CUDA_VISIBLE_DEVICES=0 \
  MUJOCO_GL=egl \
  MPLCONFIGDIR=/tmp/unitree_rl_mjlab_mplconfig \
  PYTHONUNBUFFERED=1 \
  "$PYTHON" scripts/train.py \
    L0_V2-Stage-I-wo_estimation \
    --motion_file="$MOTION_FILE" \
    --env.scene.num-envs=4096 \
    --env.commands.motion.sampling-mode=adaptive \
    --agent.run-name="$STAGE1_NAME" \
  >> "$STAGE1_LOG" 2>&1 &

STAGE1_PID="$!"
echo "$STAGE1_PID" > "$STAGE1_PID_FILE"
echo "[$(date '+%F %T')] Stage I PID: $STAGE1_PID" | tee -a "$STAGE1_LOG"
echo "[$(date '+%F %T')] Stage I log: $STAGE1_LOG" | tee -a "$STAGE1_LOG"

# ============ Wait for Stage I ============
echo "[$(date '+%F %T')] Waiting for Stage I to complete..." | tee -a "$STAGE1_LOG"

while ps -p "$STAGE1_PID" >/dev/null 2>&1; do
  sleep 60
done

echo "[$(date '+%F %T')] Stage I completed" | tee -a "$STAGE1_LOG"

# ============ Find Stage I checkpoint ============
STAGE1_RUN_DIR=$(ls -td logs/rsl_rl/l0_v2_tracking/*${STAGE1_NAME}* 2>/dev/null | head -1)
if [ -z "$STAGE1_RUN_DIR" ]; then
    echo "[ERROR] Stage I run directory not found" | tee -a "$STAGE1_LOG"
    exit 1
fi

LATEST_CKPT=$(ls -1v "$STAGE1_RUN_DIR"/model_*.pt 2>/dev/null | tail -1)
if [ -z "$LATEST_CKPT" ]; then
    echo "[ERROR] No checkpoint found in Stage I" | tee -a "$STAGE1_LOG"
    exit 1
fi

LOAD_RUN=$(basename "$STAGE1_RUN_DIR")
LOAD_CHECKPOINT=$(basename "$LATEST_CKPT")

echo "[$(date '+%F %T')] Stage I checkpoint: $LATEST_CKPT" | tee -a "$STAGE1_LOG"

# ============ Stage II ============
STAGE2_NAME="L0_V2-Stage-II-wo_estimation_RS00_v2_from_stage1_$(date +%Y%m%d_%H%M%S)"
STAGE2_LOG="logs/pipeline_${STAGE2_NAME}.log"

echo "[$(date '+%F %T')] Starting Stage II: L0_V2-Stage-II-wo_estimation (30k iterations with RS00 v2 config)" | tee -a "$STAGE1_LOG"

setsid env \
  CUDA_VISIBLE_DEVICES=0 \
  MUJOCO_GL=egl \
  MPLCONFIGDIR=/tmp/unitree_rl_mjlab_mplconfig \
  PYTHONUNBUFFERED=1 \
  "$PYTHON" scripts/train.py \
    L0_V2-Stage-II-wo_estimation \
    --motion_file="$MOTION_FILE" \
    --env.scene.num-envs=4096 \
    --env.commands.motion.sampling-mode=adaptive \
    --agent.resume=True \
    --agent.load-run="$LOAD_RUN" \
    --agent.load-checkpoint="$LOAD_CHECKPOINT" \
    --agent.run-name="$STAGE2_NAME" \
  > "$STAGE2_LOG" 2>&1 &

STAGE2_PID="$!"
echo "$STAGE2_PID" > "logs/pipeline_${STAGE2_NAME}.pid"
echo "[$(date '+%F %T')] Stage II PID: $STAGE2_PID" | tee -a "$STAGE1_LOG"
echo "[$(date '+%F %T')] Stage II log: $STAGE2_LOG" | tee -a "$STAGE1_LOG"
echo "[$(date '+%F %T')] Training pipeline launched successfully!" | tee -a "$STAGE1_LOG"
