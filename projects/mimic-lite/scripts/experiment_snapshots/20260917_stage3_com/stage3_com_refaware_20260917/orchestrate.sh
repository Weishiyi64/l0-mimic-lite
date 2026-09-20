#!/usr/bin/env bash
set -Eeuo pipefail
OUT=/data/home/zsj/stage3_com_refaware_20260917
trap 'rc=$?; printf "exit_code=%s\nfinished_at=%s\n" "$rc" "$(date -Is)" > "$OUT/records/orchestrator_exit.txt"' EXIT
for label in com05 matched refaware; do
 while [[ ! -f "$OUT/records/${label}_smoke_verification.json" ]]; do
  if [[ -f "$OUT/records/${label}_exit.txt" ]] && ! grep -q 'exit_code=0' "$OUT/records/${label}_exit.txt"; then echo "Smoke failed: $label";exit 30;fi
  sleep 15
 done
done
date -Is > "$OUT/records/allow_training"
bash "$OUT/run.sh" train com05 6 > "$OUT/records/com05_pipeline.log" 2>&1 &
p6=$!
bash "$OUT/run.sh" train refaware 7 > "$OUT/records/refaware_pipeline.log" 2>&1 &
p7=$!
wait "$p6"
bash "$OUT/run.sh" train matched 6 > "$OUT/records/matched_pipeline.log" 2>&1 &
pm=$!
wait "$p7"
wait "$pm"
bash "$OUT/run.sh" summarize com05 6
