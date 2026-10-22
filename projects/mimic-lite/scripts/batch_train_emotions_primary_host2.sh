#!/usr/bin/env bash
# Host 2: 9 fixed pending motions, including L0_SayNo_17 retrain (52.68 s).
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
exec bash "$SCRIPT_DIR/batch_train_emotions_primary.sh" \
  --recipe l0_emotions_primary_host2 "$@"
