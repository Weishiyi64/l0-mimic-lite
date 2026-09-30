#!/usr/bin/env bash
set -Eeuo pipefail
HERE=$(cd -- "$(dirname -- "$0")" && pwd)
EXP=$(dirname "$HERE")
trap 'rc=$?; printf "exit_code=%s\nfinished_at=%s\n" "$rc" "$(date -Is)" > "$EXP/records/pipeline_exit.txt"' EXIT
bash "$HERE/run.sh" prepare
bash "$HERE/run.sh" smoke
bash "$HERE/run.sh" capacity
bash "$HERE/run.sh" train
