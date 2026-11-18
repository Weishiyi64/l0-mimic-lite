#!/usr/bin/env bash
set -euo pipefail
TRAIN_REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$TRAIN_REPO_ROOT"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
exec "${MJLAB_PYTHON:-python}" -u scripts/train.py l0_flat_amp "$@"
