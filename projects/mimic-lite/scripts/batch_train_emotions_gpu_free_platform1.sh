#!/usr/bin/env bash
# Platform 1: 11 fixed motions; train serially on one GPU.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
exec bash "$SCRIPT_DIR/batch_train_emotions_gpu_free.sh" 1 "$@"
