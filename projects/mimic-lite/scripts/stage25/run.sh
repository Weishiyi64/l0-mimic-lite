#!/usr/bin/env bash
set -Eeuo pipefail
HERE=$(cd -- "$(dirname -- "$0")" && pwd)
EXP=$(dirname "$HERE")
REPO=$(cd "$EXP/../../../.." && pwd)
CE=/workspace/l0_mimic-lite/projects/mimic-lite/experiments/20260928_stage25_stance_upper_1k
DATA=/data/home/zsj/stage3_blender_k16190jj_20260917/source_inputs/blender
IMAGE=l0-mimic-lite-mjlab:2.3.2
PY=/opt/mjlab-env/bin/python
MODE=${1:?Use prepare, smoke, capacity or train}
GPU=${GPU:-6}
[[ "$GPU" == 6 || "$GPU" == 7 ]] || { echo 'Only approved GPUs 6/7'; exit 2; }
mkdir -p "$EXP/records" "$EXP/cache" "$EXP/motion_cache" "$EXP/torch_cache"
mkdir -p "$REPO/.cache"
common=(--rm --ipc=host --network=none --entrypoint "$PY"
 -e HF_HUB_OFFLINE=1 -e HF_HUB_DISABLE_TELEMETRY=1 -e MIMIC_LITE_LOCAL_ASSETS_ONLY=1
 -e PYTHONPATH="$CE/inputs:/workspace/l0_mimic-lite:/workspace/l0_mimic-lite/projects/mimic-lite"
 -e PYTHONUNBUFFERED=1 -e OMP_NUM_THREADS=4 -e MUJOCO_GL=egl
 -e WANDB_MODE=offline -e TORCHINDUCTOR_CACHE_DIR=/root/.cache/torchinductor
 -v "$REPO:/workspace/l0_mimic-lite:ro" -v "$EXP:$CE"
 -v "$DATA:/blender:ro" -v /data/home/zsj/motions:/data/home/zsj/motions:ro -v /data/home/zsj/l0_mimic-lite:/data/home/zsj/l0_mimic-lite:ro
 -v "$EXP/cache:/root/.cache/warp" -v "$EXP/motion_cache:/workspace/l0_mimic-lite/.cache"
 -v "$EXP/torch_cache:/root/.cache/torchinductor" -w /workspace/l0_mimic-lite)
cpu() { docker run "${common[@]}" "$IMAGE" "$@"; }
gpu() {
 local uuid used
 nvidia-smi > "$EXP/records/gpu_preflight_$MODE.txt"
 uuid=$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader)
 used=$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits)
 if nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -Fxq "$uuid" || ((used > 1024)); then
   echo "GPU $GPU occupied; refusing overlap" >&2; return 20
 fi
 docker run "${common[@]}" --device "nvidia.com/gpu=$GPU" "$IMAGE" "$@"
}
ddp() {
 for card in 6 7; do
  local uuid used
  uuid=$(nvidia-smi -i "$card" --query-gpu=uuid --format=csv,noheader)
  used=$(nvidia-smi -i "$card" --query-gpu=memory.used --format=csv,noheader,nounits)
  if nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -Fxq "$uuid" || ((used > 1024)); then
   echo "GPU $card occupied; refusing overlap" >&2; return 20
  fi
 done
 nvidia-smi > "$EXP/records/gpu_preflight_$MODE.txt"
 docker run "${common[@]}" --device nvidia.com/gpu=6 --device nvidia.com/gpu=7 "$IMAGE" -m torch.distributed.run --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 --master_port=29500 --nproc_per_node=2 "$@"
}
if [[ "$MODE" == prepare ]]; then
 docker image inspect "$IMAGE" --format '{{.Id}}' > "$EXP/records/image_id.txt"
 cpu "$CE/inputs/test_stage25.py"
 cpu "$CE/inputs/test_mixed_upper.py"
 cpu "$CE/inputs/prepare_runtime.py" 2>&1 | tee "$EXP/records/prepare.log"
 exit
fi
if [[ "$MODE" == verify ]]; then
 cpu "$CE/inputs/verify_checkpoint.py" "${2:?Set smoke, capacity or train}"
 exit
fi
case "$MODE" in
 smoke) ENVS=16; UPDATES=2; INTERVAL=2 ;;
 capacity) test -s "$EXP/records/smoke_verification.json"; ENVS=8192; UPDATES=2; INTERVAL=2 ;;
 train)
   test -s "$EXP/records/smoke_verification.json"
   test -s "$EXP/records/capacity_verification.json"
   ENVS=8192; UPDATES=1000; INTERVAL=250 ;;
 *) echo 'Use prepare, smoke, capacity or train'; exit 2 ;;
esac
test ! -e "$EXP/runs/$MODE" || { echo 'Refusing to overwrite run'; exit 18; }
trap 'rc=$?; printf "exit_code=%s\nfinished_at=%s\n" "$rc" "$(date -Is)" > "$EXP/records/${MODE}_exit.txt"' EXIT
ddp "$CE/inputs/train_entry.py" --config-path "$CE/inputs" --config-name finetune \
 task.num_envs="$ENVS" total_iters="$UPDATES" checkpoint_interval="$INTERVAL" upload_interval="$INTERVAL" \
 hydra.run.dir="$CE/runs/$MODE" 2>&1 | tee "$EXP/records/$MODE.log"
cpu "$CE/inputs/verify_checkpoint.py" "$MODE" | tee "$EXP/records/${MODE}_verification.log"
