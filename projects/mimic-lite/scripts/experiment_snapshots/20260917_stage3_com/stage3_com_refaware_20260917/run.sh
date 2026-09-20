#!/usr/bin/env bash
set -Eeuo pipefail
MODE=${1:?}; LABEL=${2:-com05}; GPU=${3:-6}
OUT=/data/home/zsj/stage3_com_refaware_20260917
REPO=/data/home/zsj/l0-mimic-lite-stage3-blender-k16190jj-20260917
PRIOR=/data/home/zsj/stage3_com_ablation_20260917
SOURCE=/data/home/zsj/stage3_blender_k16190jj_20260917/source_inputs
CE=/workspace/l0_mimic-lite/projects/mimic-lite/experiments/20260917_stage3_com_refaware
mkdir -p "$OUT/inputs" "$OUT/records" "$OUT/cache_$LABEL" "$OUT/motion_cache_$LABEL" "$OUT/mount_experiments/20260917_stage3_com_refaware"
if [[ ! -f "$OUT/motion_cache_$LABEL/projects.json" ]]; then
 cp -a --reflink=auto "$PRIOR/motion_cache_com0/." "$OUT/motion_cache_$LABEL/"
 cp -a --reflink=auto "$PRIOR/cache_com0/." "$OUT/cache_$LABEL/"
fi
common=(--rm --ipc=host --network=host
 -e HF_HUB_OFFLINE=1 -e HF_HUB_DISABLE_TELEMETRY=1 -e MIMIC_LITE_LOCAL_ASSETS_ONLY=1
 -e PYTHONPATH=/experiment:/prior:/workspace/l0_mimic-lite:/workspace/l0_mimic-lite/projects/mimic-lite
 -e PYTHONUNBUFFERED=1 -e OMP_NUM_THREADS=4 -e MUJOCO_GL=egl
 -v "$REPO:/workspace/l0_mimic-lite:ro" -v "$OUT:/experiment" -v "$PRIOR:/prior:ro"
 -v "$OUT/mount_experiments:/workspace/l0_mimic-lite/projects/mimic-lite/experiments:ro" -v "$OUT:$CE"
 -v "$SOURCE:/stage3-source:ro" -v "$SOURCE/blender:/blender:ro"
 -v "$OUT/motion_cache_$LABEL:/workspace/l0_mimic-lite/.cache" -v "$OUT/cache_$LABEL:/root/.cache/warp"
 -v /data/home/zsj/l0_mimic-lite:/data/home/zsj/l0_mimic-lite:ro -w /workspace/l0_mimic-lite)
cpu(){ docker run "${common[@]}" l0-mimic-lite-mjlab:2.3.2 /opt/mjlab-env/bin/python "$@"; }
gpu(){
 local uuid used
 uuid=$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader)
 used=$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits)
 if nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -Fxq "$uuid" || ((used>1024)); then echo 'GPU occupied; refusing overlap';exit 20;fi
 docker run "${common[@]}" --device "nvidia.com/gpu=$GPU" l0-mimic-lite-mjlab:2.3.2 /opt/mjlab-env/bin/python "$@"
}
if [[ "$MODE" == prepare ]]; then cpu /experiment/prepare.py;cpu /experiment/test_reference.py;exit;fi
if [[ "$MODE" == summarize ]]; then cpu /experiment/finalize.py;cpu /experiment/aggregate.py;cpu /experiment/average_report.py;exit;fi
PHASE=smoke
trap 'rc=$?; printf "phase=%s\nexit_code=%s\nfinished_at=%s\n" "$PHASE" "$rc" "$(date -Is)" > "$OUT/records/'"$LABEL"'_exit.txt"' EXIT
if [[ "$MODE" != train ]]; then
test ! -e "$OUT/runs/smoke_$LABEL"
gpu /experiment/train_entry.py --config-path /experiment/inputs --config-name "$LABEL" task.num_envs=16 total_iters=2 checkpoint_interval=2 wandb.mode=offline hydra.run.dir="$CE/runs/smoke_$LABEL" 2>&1 | tee "$OUT/records/${LABEL}_smoke.log"
cpu /experiment/verify.py "$LABEL" smoke
else
test -s "$OUT/records/${LABEL}_smoke_verification.json"
fi
if [[ "$MODE" == smoke ]]; then PHASE=smoke_pass;exit;fi
PHASE=train
test -f "$OUT/records/allow_training"
test ! -e "$OUT/runs/train_$LABEL"
gpu /experiment/train_entry.py --config-path /experiment/inputs --config-name "$LABEL" hydra.run.dir="$CE/runs/train_$LABEL" 2>&1 | tee "$OUT/records/${LABEL}_train.log"
cpu /experiment/verify.py "$LABEL" train
PHASE=eval
for ITER in 250 500; do gpu /experiment/evaluate.py "$LABEL" "$ITER" 2>&1 | tee "$OUT/records/${LABEL}_${ITER}_eval.log"; done
PHASE=completed
