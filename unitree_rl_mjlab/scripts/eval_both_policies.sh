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

cd "$REPO_DIR"

# ============ 测试 PA431040 Stage II ============
echo "[$(date '+%F %T')] Testing PA431040 Stage II checkpoint..."
PA431040_CKPT="logs/rsl_rl/l0_v2_tracking/2026-06-19_11-38-27_L0_V2-Stage-II-wo_estimation_from_stage1_20260619_113824/model_60000.pt"

CUDA_VISIBLE_DEVICES=0 \
MUJOCO_GL=egl \
MPLCONFIGDIR=/tmp/unitree_rl_mjlab_mplconfig \
PYTHONUNBUFFERED=1 \
"$PYTHON" scripts/play.py \
    L0_V2-Stage-II-wo_estimation \
    --checkpoint-file="$PA431040_CKPT" \
    --motion-file="$MOTION_FILE" \
    --num-envs=4 \
    --viewer=viser \
    --video=True

echo "[$(date '+%F %T')] PA431040 Stage II test completed."

# ============ 测试 RS00 Stage I ============
echo "[$(date '+%F %T')] Testing RS00 Stage I checkpoint..."
RS00_CKPT="logs/rsl_rl/l0_v2_tracking/2026-06-21_23-04-35_L0_V2-Stage-I-wo_estimation_RS00_20260621_230431/model_9500.pt"

CUDA_VISIBLE_DEVICES=0 \
MUJOCO_GL=egl \
MPLCONFIGDIR=/tmp/unitree_rl_mjlab_mplconfig \
PYTHONUNBUFFERED=1 \
"$PYTHON" scripts/play.py \
    L0_V2-Stage-I-wo_estimation \
    --checkpoint-file="$RS00_CKPT" \
    --motion-file="$MOTION_FILE" \
    --num-envs=4 \
    --viewer=viser \
    --video=True

echo "[$(date '+%F %T')] RS00 Stage I test completed."
