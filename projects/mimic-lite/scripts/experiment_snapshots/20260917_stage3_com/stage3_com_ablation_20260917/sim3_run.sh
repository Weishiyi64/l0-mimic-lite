#!/usr/bin/env bash
set -Eeuo pipefail
LABEL=${1:?}; GPU=${2:?}
OUT=/data/home/zsj/stage3_com_ablation_20260917
REPO=/data/home/zsj/l0-mimic-lite-stage3-blender-k16190jj-20260917
SOURCE=/data/home/zsj/stage3_blender_k16190jj_20260917/source_inputs
mkdir -p "$OUT/sim2sim_three/$LABEL"
trap 'rc=$?; echo "$rc" > "$OUT/sim2sim_three/'"$LABEL"'/exit.txt"' EXIT
uuid=$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader)
used=$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits)
if nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -Fxq "$uuid" || ((used > 1024)); then echo 'GPU occupied'; exit 20; fi
mkdir -p "$OUT/sim2sim_three/$LABEL/warp" "$OUT/sim2sim_three/$LABEL/cache"
cp -a --reflink=auto "$OUT/cache_com0/." "$OUT/sim2sim_three/$LABEL/warp/"
cp -a --reflink=auto "$OUT/motion_cache_com0/." "$OUT/sim2sim_three/$LABEL/cache/"
docker run --rm --ipc=host --network=host --device "nvidia.com/gpu=$GPU" \
 -e HF_HUB_OFFLINE=1 -e HF_HUB_DISABLE_TELEMETRY=1 -e MIMIC_LITE_LOCAL_ASSETS_ONLY=1 \
 -e PYTHONPATH=/experiment:/workspace/l0_mimic-lite:/workspace/l0_mimic-lite/projects/mimic-lite \
 -e PYTHONUNBUFFERED=1 -e OMP_NUM_THREADS=4 -e MUJOCO_GL=egl -e PYOPENGL_PLATFORM=egl \
 -e MIMIC_LITE_PYTHON=/opt/mjlab-env/bin/python \
 -v "$REPO:/workspace/l0_mimic-lite:ro" -v "$OUT:/experiment" \
 -v "$SOURCE:/stage3-source:ro" -v "$SOURCE/blender:/blender:ro" \
 -v /data/home/zsj/stage3_blender_videos_38m458kh_750:/original:ro \
 -v "$OUT/sim2sim_three/$LABEL/cache:/workspace/l0_mimic-lite/.cache" \
 -v "$OUT/sim2sim_three/$LABEL/warp:/root/.cache/warp" \
 -v /data/home/zsj/l0_mimic-lite:/data/home/zsj/l0_mimic-lite:ro \
 -w /workspace/l0_mimic-lite l0-mimic-lite-mjlab:2.3.2 \
 bash -c '/opt/mjlab-env/bin/python /experiment/sim3_export.py "$1" && /opt/mjlab-env/bin/python /experiment/sim3_render.py "$1"' sim3 "$LABEL" \
 > "$OUT/sim2sim_three/$LABEL/pipeline.log" 2>&1
