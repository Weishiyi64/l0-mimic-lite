#!/usr/bin/env bash
set -Eeuo pipefail
MODE=${1:?prepare or variant}
LABEL=${2:-com2}
GPU=${3:-6}
REPO=/data/home/zsj/l0-mimic-lite-stage3-blender-k16190jj-20260917
OUT=/data/home/zsj/stage3_com_ablation_20260917
SOURCE=/data/home/zsj/stage3_blender_k16190jj_20260917/source_inputs
CE=/workspace/l0_mimic-lite/projects/mimic-lite/experiments/20260917_stage3_com_ablation
mkdir -p "$OUT/records" "$OUT/cache_$LABEL" "$OUT/motion_cache_$LABEL" "$OUT/wandb_$LABEL"
mkdir -p "$OUT/mount_experiments/20260917_stage3_com_ablation"
if [[ ! -f "$OUT/motion_cache_$LABEL/projects.json" ]]; then
  cp -a --reflink=auto /data/home/zsj/stage3_height_compare_20260917/motion_cache_old/. "$OUT/motion_cache_$LABEL/"
  cp -a --reflink=auto "$REPO/projects/mimic-lite/experiments/20260917_stage3_blender_k16190jj/cache/." "$OUT/cache_$LABEL/"
fi
common=(--rm --ipc=host --network=host
  -e HF_HUB_OFFLINE=1 -e HF_HUB_DISABLE_TELEMETRY=1 -e MIMIC_LITE_LOCAL_ASSETS_ONLY=1
  -e PYTHONPATH=/experiment:/workspace/l0_mimic-lite:/workspace/l0_mimic-lite/projects/mimic-lite
  -e PYTHONUNBUFFERED=1 -e OMP_NUM_THREADS=4 -e MUJOCO_GL=egl -e PYOPENGL_PLATFORM=egl
  -v "$REPO:/workspace/l0_mimic-lite:ro" -v "$OUT:/experiment"
  -v "$OUT/mount_experiments:/workspace/l0_mimic-lite/projects/mimic-lite/experiments:ro" -v "$OUT:$CE"
  -v "$REPO/projects/mimic-lite/experiments/20260917_stage3_blender_k16190jj/inputs:/previous_inputs:ro"
  -v "$SOURCE:/stage3-source:ro" -v "$SOURCE/blender:/blender:ro"
  -v "$OUT/motion_cache_$LABEL:/workspace/l0_mimic-lite/.cache"
  -v "$OUT/cache_$LABEL:/root/.cache/warp" -v "$OUT/wandb_$LABEL:/tmp/wandb"
  -v /data/home/zsj/l0_mimic-lite:/data/home/zsj/l0_mimic-lite:ro
  -w /workspace/l0_mimic-lite)
cpu() { docker run "${common[@]}" l0-mimic-lite-mjlab:2.3.2 /opt/mjlab-env/bin/python "$@"; }
gpu() {
  local used uuid
  nvidia-smi > "$OUT/records/gpu_${LABEL}_${PHASE}.txt"
  uuid=$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader)
  used=$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits)
  if nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -Fxq "$uuid" || ((used > 1024)); then
    echo "GPU $GPU occupied; refusing overlap"; exit 20
  fi
  docker run "${common[@]}" --device "nvidia.com/gpu=$GPU" l0-mimic-lite-mjlab:2.3.2 /opt/mjlab-env/bin/python "$@"
}
if [[ "$MODE" == prepare ]]; then
  cpu /experiment/prepare.py | tee "$OUT/records/preflight.log"
  cpu /experiment/install_probe.py
  exit
fi
[[ "$MODE" == variant && "$LABEL" =~ ^com[02]$ ]]
PHASE=smoke
trap 'rc=$?; printf "phase=%s\nexit_code=%s\nfinished_at=%s\n" "$PHASE" "$rc" "$(date -Is)" > "$OUT/records/'"$LABEL"'_exit.txt"' EXIT
printf 'user=%s\nhost=%s\ngpu=%s\nstarted_at=%s\n' "$(id -un)" "$(hostname)" "$GPU" "$(date -Is)" > "$OUT/records/${LABEL}_launch.txt"
test ! -e "$OUT/runs/smoke_$LABEL"
gpu projects/mimic-lite/scripts/train.py --config-path /experiment/inputs --config-name "$LABEL" \
  task.num_envs=16 total_iters=2 checkpoint_interval=2 wandb.mode=offline \
  hydra.run.dir="$CE/runs/smoke_$LABEL" 2>&1 | tee "$OUT/records/${LABEL}_smoke.log"
cpu /experiment/verify.py "$LABEL" smoke | tee "$OUT/records/${LABEL}_smoke_verify.log"
PHASE=train
test ! -e "$OUT/runs/train_$LABEL"
gpu projects/mimic-lite/scripts/train.py --config-path /experiment/inputs --config-name "$LABEL" \
  hydra.run.dir="$CE/runs/train_$LABEL" 2>&1 | tee "$OUT/records/${LABEL}_train.log"
cpu /experiment/verify.py "$LABEL" train | tee "$OUT/records/${LABEL}_train_verify.log"
PHASE=eval
gpu /experiment/evaluate.py "$LABEL" blender 2>&1 | tee "$OUT/records/${LABEL}_eval.log"
PHASE=video
gpu /experiment/record.py "$LABEL" yoga 2>&1 | tee "$OUT/records/${LABEL}_yoga.log"
PHASE=completed
