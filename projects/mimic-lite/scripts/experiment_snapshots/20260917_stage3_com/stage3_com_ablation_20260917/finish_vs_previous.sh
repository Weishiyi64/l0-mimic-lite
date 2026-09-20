#!/usr/bin/env bash
set -Eeuo pipefail
OUT=/data/home/zsj/stage3_com_ablation_20260917
PHASE=yoga
trap 'rc=$?; printf "phase=%s\nexit_code=%s\nfinished_at=%s\n" "$PHASE" "$rc" "$(date -Is)" > "$OUT/records/vs_previous_comparison_exit.txt"' EXIT
run() { docker run --rm -v "$OUT:/experiment" l0-mimic-lite-mjlab:2.3.2 /opt/mjlab-env/bin/python "$@"; }
run /experiment/compose_vs_previous.py yoga > "$OUT/records/vs_previous_yoga_compose.log" 2>&1
PHASE=wait_chars
for label in previous_stage3 com2 com0; do
  while [[ ! -f "$OUT/records/vs_previous_${label}_exit.txt" ]]; do sleep 15; done
  grep -q '^exit_code=0$' "$OUT/records/vs_previous_${label}_exit.txt"
done
PHASE=chars
run /experiment/compose_vs_previous.py chars > "$OUT/records/vs_previous_chars_compose.log" 2>&1
PHASE=completed
