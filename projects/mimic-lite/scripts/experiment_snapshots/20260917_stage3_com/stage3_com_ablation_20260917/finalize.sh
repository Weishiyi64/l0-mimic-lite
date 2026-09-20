#!/usr/bin/env bash
set -Eeuo pipefail
OUT=/data/home/zsj/stage3_com_ablation_20260917
REPO=/data/home/zsj/l0-mimic-lite-stage3-blender-k16190jj-20260917
trap 'rc=$?; printf "exit_code=%s\nfinished_at=%s\n" "$rc" "$(date -Is)" > "$OUT/records/finalize_exit.txt"' EXIT
while [[ ! -f "$OUT/records/com2_exit.txt" || ! -f "$OUT/records/com0_exit.txt" ]]; do sleep 15; done
for label in com2 com0; do
  grep -q '^exit_code=0$' "$OUT/records/${label}_exit.txt"
  grep -q '^phase=completed$' "$OUT/records/${label}_exit.txt"
done
run() {
  docker run --rm -v "$OUT:/experiment" -v "$REPO:/workspace/l0_mimic-lite:ro" \
    l0-mimic-lite-mjlab:2.3.2 /opt/mjlab-env/bin/python "$@"
}
run /experiment/analyze_height.py /experiment blender > "$OUT/records/height_summary.log"
run /experiment/analyze_com.py > "$OUT/records/com_summary.log"
run /experiment/verify_isolation.py > "$OUT/records/isolation.log"
echo 'Completed paired training and diagnostic evaluation'
