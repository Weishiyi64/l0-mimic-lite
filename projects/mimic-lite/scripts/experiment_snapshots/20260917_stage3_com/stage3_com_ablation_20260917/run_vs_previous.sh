#!/usr/bin/env bash
set -Eeuo pipefail
LABEL=${1:?previous_stage3 or com2 or com0}
GPU=${2:?GPU}
OUT=/data/home/zsj/stage3_com_ablation_20260917
REPO=/data/home/zsj/l0-mimic-lite-stage3-blender-k16190jj-20260917
SOURCE=/data/home/zsj/stage3_blender_k16190jj_20260917/source_inputs
trap 'rc=$?; printf "exit_code=%s\nfinished_at=%s\n" "$rc" "$(date -Is)" > "$OUT/records/vs_previous_'"$LABEL"'_exit.txt"' EXIT
test -s "$OUT/records/video_comparison_preflight.json"
mkdir -p "$OUT/cache_$LABEL" "$OUT/motion_cache_$LABEL"
if [[ "$LABEL" == previous_stage3 ]]; then
  cp -a --reflink=auto "$OUT/cache_com2/." "$OUT/cache_$LABEL/"
  cp -a --reflink=auto "$OUT/motion_cache_com2/." "$OUT/motion_cache_$LABEL/"
fi
uuid=$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader)
used=$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits)
if nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -Fxq "$uuid" || ((used > 1024)); then
  echo "GPU $GPU occupied; refusing overlap"; exit 20
fi
docker run --rm --ipc=host --network=host --device "nvidia.com/gpu=$GPU" \
  -e HF_HUB_OFFLINE=1 -e HF_HUB_DISABLE_TELEMETRY=1 -e MIMIC_LITE_LOCAL_ASSETS_ONLY=1 \
  -e PYTHONPATH=/experiment:/workspace/l0_mimic-lite:/workspace/l0_mimic-lite/projects/mimic-lite \
  -e PYTHONUNBUFFERED=1 -e OMP_NUM_THREADS=4 -e MUJOCO_GL=egl -e PYOPENGL_PLATFORM=egl \
  -v "$REPO:/workspace/l0_mimic-lite:ro" -v "$OUT:/experiment" \
  -v "$SOURCE:/stage3-source:ro" -v "$SOURCE/blender:/blender:ro" \
  -v "$OUT/motion_cache_$LABEL:/workspace/l0_mimic-lite/.cache" -v "$OUT/cache_$LABEL:/root/.cache/warp" \
  -v /data/home/zsj/l0_mimic-lite:/data/home/zsj/l0_mimic-lite:ro \
  -w /workspace/l0_mimic-lite l0-mimic-lite-mjlab:2.3.2 \
  /opt/mjlab-env/bin/python /experiment/record_vs_previous.py "$LABEL" chars \
  2>&1 | tee "$OUT/records/vs_previous_${LABEL}_chars.log"
