#!/usr/bin/env bash
set -Eeuo pipefail
OUT=/data/home/zsj/stage3_com_ablation_20260917
trap 'rc=$?; echo "$rc" > "$OUT/sim2sim_three/comparison_exit.txt"' EXIT
for label in original footfix nocom; do
 while [[ ! -f "$OUT/sim2sim_three/$label/exit.txt" ]]; do sleep 15; done
 [[ $(cat "$OUT/sim2sim_three/$label/exit.txt") == 0 ]] || exit 30
done
docker run --rm -e OMP_NUM_THREADS=4 -v "$OUT:/experiment" l0-mimic-lite-mjlab:2.3.2 /opt/mjlab-env/bin/python /experiment/sim3_compose.py > "$OUT/sim2sim_three/compose.log" 2>&1
